"""
CLI entry point.

Usage:
    python cli.py run config/example.yaml
    python cli.py run config/example.yaml --dry-run
    python cli.py run config/example.yaml --scorers image_reward hpsv2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from experiment import Experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Diffusion model experiment framework: compare models, schedulers, and reward scores.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- run subcommand ---
    run_parser = subparsers.add_parser("run", help="Run an experiment from a YAML config.")
    run_parser.add_argument("config", type=Path, help="Path to experiment YAML config file.")
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the number of combinations without generating images.",
    )
    run_parser.add_argument(
        "--scorers",
        nargs="+",
        metavar="SCORER",
        help="Override scorers list from config (e.g. --scorers image_reward hpsv2).",
    )
    run_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose (DEBUG) logging.",
    )

    args = parser.parse_args()

    # Configure logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "run":
        config = load_config(args.config)

        # CLI --scorers overrides config value
        if args.scorers:
            config["scorers"] = args.scorers

        experiment = Experiment(config)
        experiment.run(dry_run=args.dry_run)


def load_config(path: Path) -> dict:
    """Load and minimally validate a YAML experiment config."""
    if not path.exists():
        print(f"Error: config file not found: {path}", file=sys.stderr)
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Minimal validation
    required_top_keys = ["experiment", "models", "prompts"]
    for key in required_top_keys:
        if key not in config:
            print(f"Error: config missing required key '{key}'", file=sys.stderr)
            sys.exit(1)

    if not config.get("models"):
        print("Error: config 'models' list is empty.", file=sys.stderr)
        sys.exit(1)

    if not config.get("prompts"):
        print("Error: config 'prompts' list is empty.", file=sys.stderr)
        sys.exit(1)

    # Defaults for optional keys
    config.setdefault("schedulers", ["ddim"])
    config.setdefault("seeds", [42])
    config.setdefault("scorers", [])
    config.setdefault("generation", {})
    config.setdefault("results", {})

    return config


if __name__ == "__main__":
    main()
