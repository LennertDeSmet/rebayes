import glob
import os

import matplotlib.pyplot as plt
import pandas as pd


def read_lightning_logs(log_dir: str) -> pd.DataFrame:
    """Read ``metrics.csv`` from a Lightning log directory.

    Args:
        log_dir: Log directory such as ``lightning_logs/version_0``.

    Returns:
        The metrics as a DataFrame.
    """
    metrics_path = os.path.join(log_dir, "metrics.csv")

    # Otherwise log_dir is a parent such as lightning_logs/. Use its latest version.
    if not os.path.exists(metrics_path):
        versions = glob.glob(os.path.join(log_dir, "version_*"))

        if versions:
            versions.sort(key=lambda x: int(x.split("_")[-1]))
            latest_version = versions[-1]
            metrics_path = os.path.join(latest_version, "metrics.csv")

    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Could not find metrics.csv in {log_dir}")

    return pd.read_csv(metrics_path)


def plot_lightning_logs(
    log_dir: str, metrics: list[str] = ["train/loss", "val/loss"], ax=None
):
    """Plot metrics from Lightning logs.

    Args:
        log_dir: Path to the log directory.
        metrics: Names of the metrics to plot.
        ax: Matplotlib axes to plot on.
    """
    df = read_lightning_logs(log_dir)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    for metric in metrics:
        if metric in df.columns:
            # Metrics are logged at different steps, so each has NaNs elsewhere.
            metric_df = df[["step", metric]].dropna()
            ax.plot(metric_df["step"], metric_df[metric], label=metric)

    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    ax.set_title("Training Metrics")
    ax.legend()
    ax.grid(True)

    return ax
