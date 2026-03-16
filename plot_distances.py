import argparse
import ast
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def calculate_distances(tensor_list):
    """
    Calculate the mean L2 distance from each tensor to all OTHER tensors in the list.
    Args:
        tensor_list: list of 1D torch.Tensor or numpy arrays
    Returns:
        list of mean distances corresponding to each tensor
    """
    if not tensor_list:
        return []
    
    # Stack into a single 2D matrix (N, D)
    stacked = torch.stack(tensor_list)
    N = stacked.shape[0]
    
    if N <= 1:
        return [0.0] * N

    distances = []
    for i in range(N):
        # Calculate distance from tensor i to all other tensors
        # We can do this efficiently using broadcasting
        diff = stacked - stacked[i]
        # L2 norm (Euclidean distance)
        dist = torch.linalg.norm(diff, dim=1)
        
        # Exclude distance to itself (which is 0)
        # Sum of distances divided by N-1
        mean_dist = dist.sum().item() / (N - 1)
        distances.append(mean_dist)
        
    return distances


def calculate_cross_distances(source_list, target_list):
    """
    Calculate the mean L2 distance from each tensor in source_list to all tensors in target_list
    (excluding the corresponding index).
    """
    if not source_list or not target_list or len(source_list) != len(target_list):
        return []

    stacked_target = torch.stack(target_list)
    N = len(source_list)
    
    if N <= 1:
        return [0.0] * N

    distances = []
    for i in range(N):
        diff = stacked_target - source_list[i]
        dist = torch.linalg.norm(diff, dim=1)
        
        # Exclude the corresponding index (e.g. noise i to latent i)
        dist_sum = dist.sum() - dist[i]
        mean_dist = dist_sum.item() / (N - 1)
        distances.append(mean_dist)

    return distances


def calculate_cross_angles(source_list, target_list):
    """
    Calculate the mean angle (in degrees, ignoring sign/direction so max is 90) 
    from each tensor in source_list to all tensors in target_list 
    (excluding the corresponding index).
    """
    if not source_list or not target_list or len(source_list) != len(target_list):
        return []

    stacked_target = torch.stack(target_list)
    N = len(source_list)
    
    if N <= 1:
        return [0.0] * N

    angles = []
    # Normalize target tensors
    target_norms = torch.linalg.norm(stacked_target, dim=1)
    # Avoid division by zero
    target_norms = torch.clamp(target_norms, min=1e-8)
    stacked_target_normalized = stacked_target / target_norms.unsqueeze(1)

    for i in range(N):
        source = source_list[i]
        source_norm = torch.linalg.norm(source)
        if source_norm < 1e-8:
            source_normalized = source * 0.0
        else:
            source_normalized = source / source_norm
            
        # Cosine similarity
        cos_sim = torch.mv(stacked_target_normalized, source_normalized)
        
        # Absolute cosine similarity to ignore direction (opposite vectors have angle 0)
        abs_cos_sim = torch.abs(cos_sim)
        
        # Clamp to [0, 1] to avoid NaNs in arccos due to floating point inaccuracies
        abs_cos_sim = torch.clamp(abs_cos_sim, 0.0, 1.0)
        
        # Calculate angle in radians
        angle_rad = torch.acos(abs_cos_sim)
        
        # Convert to degrees
        angle_deg = torch.rad2deg(angle_rad)
        
        # Exclude the corresponding index (e.g. noise i to latent i)
        angle_sum = angle_deg.sum() - angle_deg[i]
        mean_angle = angle_sum.item() / (N - 1)
        angles.append(mean_angle)

    return angles


def main():
    parser = argparse.ArgumentParser(description="Plot latent/noise distance vs scores")
    parser.add_argument("--exp-dir", type=str, required=True, help="Path to experiment output dir (e.g. outputs/scheduler_seeds)")
    parser.add_argument("--scorer", type=str, default="image_reward", help="Name of the scorer to use for Y-axis")
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    results_csv = exp_dir / "results.csv"
    latents_dir = exp_dir / "latents"
    plots_dir = exp_dir / "plots"

    if not results_csv.exists():
        logger.error(f"Cannot find {results_csv}")
        return
    if not latents_dir.exists():
        logger.error(f"Cannot find {latents_dir}")
        return

    plots_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading results from {results_csv}")
    df = pd.read_csv(results_csv)

    if args.scorer not in df.columns:
        logger.error(f"Scorer '{args.scorer}' not found in CSV columns: {df.columns.tolist()}")
        return

    # Drop rows missing the specified score or filename
    df = df.dropna(subset=[args.scorer, "filename"]).reset_index(drop=True)
    
    if len(df) <= 1:
        logger.error("Not enough data points to compute distances (need > 1).")
        return

    latents = []
    noises = []
    valid_indices = []

    logger.info("Loading tensors...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        filename = row["filename"]
        
        latent_file = latents_dir / filename.replace(".png", "_latent.pt")
        noise_file = latents_dir / filename.replace(".png", "_noise.pt")
        
        if latent_file.exists() and noise_file.exists():
            try:
                # Load and flatten to 1D
                latent_tensor = torch.load(latent_file, map_location="cpu").flatten().float()
                noise_tensor = torch.load(noise_file, map_location="cpu").flatten().float()
                
                latents.append(latent_tensor)
                noises.append(noise_tensor)
                valid_indices.append(idx)
            except Exception as e:
                logger.warning(f"Failed to load tensors for {filename}: {e}")
        else:
            logger.warning(f"Missing latent or noise file for {filename}")

    if not valid_indices:
        logger.error("No valid tensor pairs found.")
        return

    # Filter df to only include rows where we successfully loaded tensors
    df = df.iloc[valid_indices].reset_index(drop=True)
    scores = df[args.scorer].values

    logger.info("Calculating latent-to-latents distances...")
    latent_distances = calculate_distances(latents)
    
    logger.info("Calculating noise-to-latents distances...")
    noise_to_latent_distances = calculate_cross_distances(noises, latents)

    logger.info("Calculating noise-to-latents angles...")
    noise_to_latent_angles = calculate_cross_angles(noises, latents)

    # Put into DataFrame for Seaborn
    plot_df = pd.DataFrame({
        "Latent Distance": latent_distances,
        "Noise-to-Latent Distance": noise_to_latent_distances,
        "Noise-to-Latent Angle": noise_to_latent_angles,
        "Score": scores,
        "Model": df["model_alias"],
        "Scheduler": df["scheduler"],
        "Seed": df["seed"]
    })

    # 1. Plot Latent Distance vs Score
    logger.info("Generating plot 1: Latent distance vs Score")
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=plot_df,
        x="Latent Distance",
        y="Score",
        hue="Scheduler",
        style="Model",
        s=80,
        alpha=0.7,
        ax=ax1
    )
    ax1.set_title(f"Score ({args.scorer}) vs Mean distance to other Latents")
    ax1.set_xlabel("Mean L2 Distance (Latent to other Latents)")
    ax1.set_ylabel(f"Score ({args.scorer})")
    ax1.grid(True, linestyle="--", alpha=0.5)
    
    # Put legend outside
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    out_path1 = plots_dir / "scatter_latent_dist_vs_score.png"
    fig1.savefig(out_path1, dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # 2. Plot Noise-to-Latent Distance vs Score
    logger.info("Generating plot 2: Noise-to-Latent distance vs Score")
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=plot_df,
        x="Noise-to-Latent Distance",
        y="Score",
        hue="Scheduler",
        style="Model",
        s=80,
        alpha=0.7,
        ax=ax2
    )
    ax2.set_title(f"Score ({args.scorer}) vs Mean distance (Noise to all other Latents)")
    ax2.set_xlabel("Mean L2 Distance (Noise to other Latents)")
    ax2.set_ylabel(f"Score ({args.scorer})")
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    # Put legend outside
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    out_path2 = plots_dir / "scatter_noise_to_latent_dist_vs_score.png"
    fig2.savefig(out_path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    # 3. Plot Noise-to-Latent Angle vs Score
    logger.info("Generating plot 3: Noise-to-Latent angle vs Score")
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    sns.scatterplot(
        data=plot_df,
        x="Noise-to-Latent Angle",
        y="Score",
        hue="Scheduler",
        style="Model",
        s=80,
        alpha=0.7,
        ax=ax3
    )
    ax3.set_title(f"Score ({args.scorer}) vs Mean Angle (Noise to all other Latents)")
    ax3.set_xlabel("Mean Angle (Degrees, direction-agnostic)")
    ax3.set_ylabel(f"Score ({args.scorer})")
    ax3.grid(True, linestyle="--", alpha=0.5)
    
    # Put legend outside
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    out_path3 = plots_dir / "scatter_noise_to_latent_angle_vs_score.png"
    fig3.savefig(out_path3, dpi=150, bbox_inches="tight")
    plt.close(fig3)

    logger.info(f"Plots saved successfully in {plots_dir}")
    logger.info(f" - {out_path1.name}")
    logger.info(f" - {out_path2.name}")
    logger.info(f" - {out_path3.name}")


if __name__ == "__main__":
    main()
