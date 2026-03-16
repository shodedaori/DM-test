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


def calculate_smoothness(trajectory):
    """
    Calculate the smoothness of a diffusion trajectory based on angles.
    We define smoothness as the standard deviation (or variance) 
    of the angle changes between consecutive step vectors.
    
    A lower variance means the direction changes are consistent (smoother curve).
    A higher variance means the trajectory zig-zags erratically.
    """
    if not trajectory or len(trajectory) < 3:
        # We need at least 3 points to get 2 vectors to measure an angle between
        return 0.0

    step_angles = []
    
    # Calculate the direction vector for each step
    step_vectors = []
    for i in range(1, len(trajectory)):
        # Direction vector from step i-1 to i
        vec = (trajectory[i] - trajectory[i-1]).flatten().float()
        
        # Normalize the vector
        norm = torch.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        else:
            vec = vec * 0.0
            
        step_vectors.append(vec)
        
    # Calculate angle between consecutive direction vectors
    for i in range(1, len(step_vectors)):
        vec1 = step_vectors[i-1]
        vec2 = step_vectors[i]
        
        # Avoid zero vectors
        if torch.sum(torch.abs(vec1)) < 1e-8 or torch.sum(torch.abs(vec2)) < 1e-8:
            step_angles.append(0.0)
            continue
            
        # Cosine similarity
        cos_sim = torch.dot(vec1, vec2)
        
        # Clamp to avoid NaN in acos
        cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
        
        # Calculate angle in degrees
        angle_rad = torch.acos(cos_sim)
        angle_deg = torch.rad2deg(angle_rad)
        
        step_angles.append(angle_deg.item())
        
    # Standard deviation of angular changes
    # Smaller std = smoother turn rate
    std_dev = np.std(step_angles) if step_angles else 0.0
    
    return std_dev


def main():
    parser = argparse.ArgumentParser(description="Plot trajectory smoothness vs scores")
    parser.add_argument("--exp-dir", type=str, required=True, help="Path to experiment output dir")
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
    
    if len(df) == 0:
        logger.error("No valid data points found in CSV.")
        return

    smoothness_vals = []
    valid_indices = []

    logger.info("Loading trajectories...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        filename = row["filename"]
        traj_file = latents_dir / filename.replace(".png", "_trajectory.pt")
        
        if traj_file.exists():
            try:
                # Load the list of tensors
                trajectory = torch.load(traj_file, map_location="cpu")
                
                # Ensure it's a list of tensors
                if isinstance(trajectory, list) and len(trajectory) > 1:
                    smoothness = calculate_smoothness(trajectory)
                    smoothness_vals.append(smoothness)
                    valid_indices.append(idx)
                else:
                    logger.warning(f"Trajectory for {filename} is invalid or has <2 steps")
            except Exception as e:
                logger.warning(f"Failed to load trajectory for {filename}: {e}")
        else:
            logger.warning(f"Missing trajectory file for {filename}")

    if not valid_indices:
        logger.error("No valid trajectory files found (Did you enable save_trajectory: true?).")
        return

    # Filter df to only include rows where we successfully loaded trajectories
    df = df.iloc[valid_indices].reset_index(drop=True)
    scores = df[args.scorer].values

    # Put into DataFrame for Seaborn
    plot_df = pd.DataFrame({
        "Smoothness (Angular Std Dev)": smoothness_vals,
        "Score": scores,
        "Model": df["model_alias"],
        "Scheduler": df["scheduler"],
        "Seed": df["seed"]
    })

    # Plot Smoothness vs Score
    logger.info("Generating plot: Angular Smoothness vs Score")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # We invert the X axis so that "Smoother" (lower std dev) is on the right
    sns.scatterplot(
        data=plot_df,
        x="Smoothness (Angular Std Dev)",
        y="Score",
        hue="Scheduler",
        style="Model",
        s=80,
        alpha=0.7,
        ax=ax
    )
    
    ax.set_title(f"Score ({args.scorer}) vs Trajectory Angular Smoothness")
    ax.set_xlabel("Trajectory 'Zig-zag' (Angle Change Std Dev) → Lower is Smoother")
    ax.set_ylabel(f"Score ({args.scorer})")
    ax.grid(True, linestyle="--", alpha=0.5)
    
    # Invert x-axis to make it intuitive: further right = smoother
    ax.invert_xaxis()
    ax.set_xlabel("← More Erratic Turns | Smoother Curve (Lower Angular Std Dev) →")
    
    # Put legend outside
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    out_path = plots_dir / "scatter_smoothness_vs_score.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Plot saved successfully in {plots_dir}")
    logger.info(f" - {out_path.name}")


if __name__ == "__main__":
    main()
