"""Result writing and plotting utilities."""
from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def make_bar_plot(df: pd.DataFrame, workload: str, metric: str, ylabel: str, out_path: Path) -> None:
    sub = df[df["workload"] == workload].copy().sort_values(metric)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(sub["method"], sub[metric])
    ax.set_ylabel(ylabel); ax.tick_params(axis="x", rotation=35)
    for tick in ax.get_xticklabels(): tick.set_ha("right")
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300); plt.close(fig)


def make_line_plot(df: pd.DataFrame, x_col: str, y_col: str, ylabel: str, out_path: Path, group: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    if group and group in df.columns:
        for name, g in df.groupby(group):
            ax.plot(g[x_col], g[y_col], marker="o", label=str(name))
        ax.legend(frameon=False)
    else:
        ax.plot(df[x_col], df[y_col], marker="o")
    ax.set_xlabel(x_col.replace("_", " ").title()); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25); fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300); plt.close(fig)


def make_drift_plot(task_df: pd.DataFrame, metric: str, ylabel: str, out_path: Path, rolling: int = 50) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for method, g in task_df.groupby("method"):
        # Average across seeds at each task index, then smooth.
        mean = g.groupby("task_id")[metric].mean().sort_index()
        ax.plot(mean.index, mean.rolling(rolling, min_periods=1).mean(), label=method)
    if len(task_df):
        max_task = int(task_df["task_id"].max()) + 1
        ax.axvline(max_task * 0.33, linestyle="--", linewidth=1)
        ax.axvline(max_task * 0.66, linestyle="--", linewidth=1)
    ax.set_xlabel("Task index"); ax.set_ylabel(ylabel); ax.legend(frameon=False)
    ax.grid(alpha=0.25); fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300); plt.close(fig)


def write_manifest(out_dir: Path, metadata: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "experiment_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
