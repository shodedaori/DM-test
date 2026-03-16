import argparse
import logging
import sys
from pathlib import Path

import yaml

from experiment import Experiment

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run diffusion with noise optimized towards latents")
    parser.add_argument("--config", type=str, required=True, help="Path to the experiment config (e.g. config/example.yaml)")
    parser.add_argument("--prev-dir", type=str, required=True, help="Path to previous experiment outputs (e.g. outputs/ddim-15steps-100images-trajectory)")
    parser.add_argument("--alpha", type=float, default=0.05, help="Optimization strength (0.0 to 1.0). Higher means closer to latent.")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Inject optimization settings into the config
    if "generation" not in config:
        config["generation"] = {}
        
    prev_dir = Path(args.prev_dir)
    latents_dir = prev_dir / "latents"
    
    if not latents_dir.exists():
        logger.error(f"Latents directory not found in previous experiment: {latents_dir}")
        sys.exit(1)
        
    results_csv = prev_dir / "results.csv"
    if not results_csv.exists():
        logger.error(f"results.csv not found in previous experiment: {results_csv}")
        sys.exit(1)
        
    config["generation"]["optimize_noise_dir"] = str(latents_dir)
    config["generation"]["optimize_noise_csv"] = str(results_csv)
    config["generation"]["optimize_noise_alpha"] = args.alpha
    
    # Modify the output experiment name so it creates a new folder
    original_name = config["experiment"].get("name", "experiment")
    # Clean previous optimization markers if they somehow exist
    clean_name = original_name.split("_opt_alpha")[0]
    new_name = f"{clean_name}_opt_alpha{args.alpha}"
    config["experiment"]["name"] = new_name

    logger.info(f"Starting optimized run: {new_name}")
    logger.info(f"Targeting latents from: {latents_dir} with alpha={args.alpha}")

    # Run the standard experiment pipeline, but with our injected config options
    exp = Experiment(config)
    exp.run()


if __name__ == "__main__":
    main()
