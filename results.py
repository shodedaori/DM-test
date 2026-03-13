"""
Results persistence and visualization.

ResultsWriter accumulates records during the experiment run, then saves
to CSV/JSON. generate_plots() produces violin, box, and heatmap comparisons.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ResultRecord:
    """One row in the results table. Corresponds to one generated image."""

    model_alias: str
    model_id: str
    scheduler: str
    prompt: str
    prompt_index: int
    seed: int
    filename: str
    scores: dict[str, Optional[float]] = field(default_factory=dict)


class ResultsWriter:
    """Accumulates ResultRecord objects and serializes them to disk."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.records: list[ResultRecord] = []

    def add(self, record: ResultRecord) -> None:
        self.records.append(record)

    def save_csv(self, path: Optional[Path] = None) -> Path:
        """Flatten scores dict into columns and write CSV."""
        import pandas as pd

        path = path or (self.output_dir / "results.csv")
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        logger.info(f"Results saved to CSV: {path}")
        return path

    def save_json(self, path: Optional[Path] = None) -> Path:
        """Write full records (with nested scores dict) as JSON."""
        path = path or (self.output_dir / "results.json")
        data = [asdict(r) for r in self.records]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to JSON: {path}")
        return path

    def to_dataframe(self):
        """
        Convert records to a flat pandas DataFrame.
        Each scorer becomes its own column.
        """
        import pandas as pd

        rows = []
        for r in self.records:
            row = {
                "model_alias": r.model_alias,
                "model_id": r.model_id,
                "scheduler": r.scheduler,
                "prompt": r.prompt,
                "prompt_index": r.prompt_index,
                "seed": r.seed,
                "filename": r.filename,
            }
            row.update(r.scores)
            rows.append(row)
        return pd.DataFrame(rows)


def generate_plots(df, output_dir: Path, plot_types: list[str]) -> None:
    """
    Dispatch to individual plot functions based on config plot_types.
    One figure per scorer per plot type.
    """
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Detect scorer column names (everything after the fixed metadata columns)
    meta_cols = {"model_alias", "model_id", "scheduler", "prompt", "prompt_index", "seed", "filename"}
    scorer_cols = [c for c in df.columns if c not in meta_cols]

    if not scorer_cols:
        logger.warning("No scorer columns found in results, skipping plots.")
        return

    dispatch = {
        "violin": plot_violin,
        "box": plot_box,
        "heatmap": plot_heatmap,
    }

    for plot_type in plot_types:
        if plot_type not in dispatch:
            logger.warning(f"Unknown plot type '{plot_type}', skipping.")
            continue
        for scorer_name in scorer_cols:
            scorer_df = df[["model_alias", "scheduler", scorer_name]].dropna(subset=[scorer_name])
            if scorer_df.empty:
                logger.warning(f"No valid scores for scorer '{scorer_name}', skipping plot.")
                continue
            out_path = plots_dir / f"{plot_type}__{scorer_name}.png"
            try:
                dispatch[plot_type](scorer_df, scorer_name, out_path)
                logger.info(f"Plot saved: {out_path}")
            except Exception as exc:
                logger.warning(f"Failed to generate {plot_type} plot for {scorer_name}: {exc}")


def plot_violin(df, scorer_name: str, output_path: Path) -> None:
    """
    Violin plot: x = scheduler, y = score, hue = model_alias.
    Shows score distribution per scheduler across all prompts × seeds.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(max(10, len(df["scheduler"].unique()) * 1.5), 6))
    sns.violinplot(
        data=df,
        x="scheduler",
        y=scorer_name,
        hue="model_alias",
        ax=ax,
        inner="box",
        cut=0,
    )
    ax.set_title(f"Score Distribution by Scheduler — {scorer_name}")
    ax.set_xlabel("Scheduler")
    ax.set_ylabel(scorer_name)
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_box(df, scorer_name: str, output_path: Path) -> None:
    """
    Box plot version of the same layout.
    Useful when sample size is small and violin shapes are unreliable.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(max(10, len(df["scheduler"].unique()) * 1.5), 6))
    sns.boxplot(
        data=df,
        x="scheduler",
        y=scorer_name,
        hue="model_alias",
        ax=ax,
    )
    ax.set_title(f"Score Distribution by Scheduler — {scorer_name}")
    ax.set_xlabel("Scheduler")
    ax.set_ylabel(scorer_name)
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_heatmap(df, scorer_name: str, output_path: Path) -> None:
    """
    Heatmap: rows = model_alias, columns = scheduler, cells = mean score.
    Annotated with values. Good for quick cross-comparison at a glance.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    pivot = df.pivot_table(
        values=scorer_name,
        index="model_alias",
        columns="scheduler",
        aggfunc="mean",
    )

    fig, ax = plt.subplots(
        figsize=(max(8, len(pivot.columns) * 1.2), max(4, len(pivot.index) * 0.8))
    )
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(f"Mean Score Heatmap — {scorer_name}")
    ax.set_xlabel("Scheduler")
    ax.set_ylabel("Model")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
