"""
Experiment orchestrator.

Ties together generator, scorers, and results writer into a single run loop.
The main loop interleaves generation and scoring (generate one image, score it,
record, move on) to avoid accumulating all images in RAM.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

from generator import (
    GenerationConfig,
    PipelineCache,
    generate_image,
    make_filename,
    swap_scheduler,
)
from results import ResultRecord, ResultsWriter, generate_plots
from scorers import BaseScorer, build_scorers, score_image

logger = logging.getLogger(__name__)


class Experiment:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.name = config["experiment"]["name"]
        self.output_dir = (
            Path(config["experiment"].get("output_dir", "./outputs")) / self.name
        )
        self.pipeline_cache = PipelineCache()

    def run(self, dry_run: bool = False) -> None:
        """
        Main execution entry point.

        1. Compute and print all combinations
        2. If dry_run: stop here
        3. Build and load scorers
        4. For each model: load pipeline, iterate over (scheduler × prompt × seed)
        5. Save results + generate plots
        """
        combinations = self._get_combinations()
        total = len(combinations)
        logger.info(f"Experiment: {self.name}")
        logger.info(f"Total combinations: {total}")
        self._print_summary(combinations)

        if dry_run:
            print(f"\n[dry-run] Would generate {total} images. Exiting.")
            return

        self._setup_output_dirs()
        results_writer = ResultsWriter(self.output_dir)

        # Load scorers once before the generation loop
        scorer_keys = self.config.get("scorers", [])
        scorer_device = self._infer_scorer_device()
        scorers: list[BaseScorer] = []
        if scorer_keys:
            scorers = build_scorers(scorer_keys, device=scorer_device)
            for s in scorers:
                s.load()

        # Group combinations by model to minimize pipeline reloads
        models = self.config["models"]
        for model_cfg in models:
            model_combos = [c for c in combinations if c.model_id == model_cfg["id"]]
            if not model_combos:
                continue

            pipeline = self.pipeline_cache.get_pipeline(
                model_cfg["id"], model_cfg.get("dtype", "float16"), model_cfg.get("device", "cuda")
            )

            current_scheduler = None
            for i, cfg in enumerate(model_combos):
                # Only swap scheduler when it actually changes (cheap but not free)
                if cfg.scheduler_key != current_scheduler:
                    swap_scheduler(pipeline, cfg.scheduler_key)
                    current_scheduler = cfg.scheduler_key

                logger.info(
                    f"[{i + 1}/{len(model_combos)}] "
                    f"{cfg.alias} / {cfg.scheduler_key} / "
                    f"prompt{cfg.prompt_index:02d} / seed{cfg.seed}"
                )

                image = generate_image(pipeline, cfg)
                filename = make_filename(cfg)
                self._save_image(image, filename)

                scores = score_image(image, cfg.prompt, scorers)

                results_writer.add(
                    ResultRecord(
                        model_alias=cfg.alias,
                        model_id=cfg.model_id,
                        scheduler=cfg.scheduler_key,
                        prompt=cfg.prompt,
                        prompt_index=cfg.prompt_index,
                        seed=cfg.seed,
                        filename=filename,
                        scores=scores,
                    )
                )

        self.pipeline_cache.clear()

        results_cfg = self.config.get("results", {})
        if results_cfg.get("save_csv", True):
            results_writer.save_csv()
        if results_cfg.get("save_json", True):
            results_writer.save_json()
        if results_cfg.get("generate_plots", True) and scorer_keys:
            plot_types = results_cfg.get("plot_types", ["violin", "box", "heatmap"])
            df = results_writer.to_dataframe()
            generate_plots(df, self.output_dir, plot_types)

        logger.info(f"Experiment complete. Outputs in: {self.output_dir}")

    def _get_combinations(self) -> list[GenerationConfig]:
        """
        Expand the full Cartesian product: models × schedulers × prompts × seeds.
        Returns a list of GenerationConfig dataclasses, ordered by model first
        (so we minimise pipeline reloads).
        """
        gen_cfg = self.config.get("generation", {})
        num_steps = gen_cfg.get("num_inference_steps", 30)
        guidance = gen_cfg.get("guidance_scale", 7.5)
        width = gen_cfg.get("width", 512)
        height = gen_cfg.get("height", 512)

        prompts = self.config.get("prompts", [""])
        schedulers = self.config.get("schedulers", ["ddim"])
        seeds = self.config.get("seeds", [42])
        models = self.config.get("models", [])

        combinations = []
        for model_cfg in models:
            for scheduler_key, (p_idx, prompt), seed in itertools.product(
                schedulers, enumerate(prompts), seeds
            ):
                combinations.append(
                    GenerationConfig(
                        model_id=model_cfg["id"],
                        alias=model_cfg.get("alias", model_cfg["id"].split("/")[-1]),
                        dtype=model_cfg.get("dtype", "float16"),
                        device=model_cfg.get("device", "cuda"),
                        scheduler_key=scheduler_key,
                        prompt=prompt,
                        prompt_index=p_idx,
                        seed=seed,
                        num_inference_steps=num_steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                    )
                )
        return combinations

    def _setup_output_dirs(self) -> None:
        (self.output_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "plots").mkdir(parents=True, exist_ok=True)

    def _save_image(self, image, filename: str) -> Path:
        path = self.output_dir / "images" / filename
        image.save(path)
        return path

    def _infer_scorer_device(self) -> str:
        """Use the device of the first model config, default to cuda."""
        models = self.config.get("models", [])
        if models:
            return models[0].get("device", "cuda")
        return "cuda"

    def _print_summary(self, combinations: list[GenerationConfig]) -> None:
        models = {c.alias for c in combinations}
        schedulers = {c.scheduler_key for c in combinations}
        seeds = {c.seed for c in combinations}
        prompt_count = len({c.prompt_index for c in combinations})
        scorers = self.config.get("scorers", [])

        print(f"\n{'=' * 50}")
        print(f"  Experiment: {self.name}")
        print(f"  Models:     {sorted(models)}")
        print(f"  Schedulers: {sorted(schedulers)}")
        print(f"  Prompts:    {prompt_count}")
        print(f"  Seeds:      {sorted(seeds)}")
        print(f"  Scorers:    {scorers}")
        print(f"  Total:      {len(combinations)} images")
        print(f"  Output:     {self.output_dir}")
        print(f"{'=' * 50}\n")
