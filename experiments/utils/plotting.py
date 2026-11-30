from __future__ import annotations
from typing import Dict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.ticker import MaxNLocator, FuncFormatter

from experiments.utils.metrics import Metric


def _draw_drift_markers(ax, dataset_name: str, drift_markers: dict, alpha: float = 0.75) -> None:
    info = drift_markers.get(dataset_name, None)
    if not info:
        return

    points = info.get("points", [])
    width = int(info.get("width", 0))

    for p in points:
        # drift instant marker
        ax.axvline(p, color="red", linestyle="--", linewidth=1.0, alpha=alpha)

        # optional drift window shading
        if width and width > 0:
            left = max(0, p - width // 2)
            right = p + width // 2
            ax.axvspan(left, right, color="red", alpha=0.08, linewidth=0)


def set_plot_style(plotting_config: dict, aspect_ratio=0.618, dpi=None) -> None:
    inches_per_pt = 1 / 72.27
    font_size = plotting_config["overleaf_font_size"]
    fig_width_in = plotting_config["overleaf_text_width_pt"] * inches_per_pt
    fig_height_in = fig_width_in * aspect_ratio

    if dpi == None: dpi = plotting_config["default_dpi"]

    plt.rcdefaults()
    plt.rcParams.update({
        "text.usetex": True,
        "figure.figsize": (fig_width_in, fig_height_in),
        "figure.dpi": dpi,
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 2,
        "ytick.labelsize": font_size - 2,
        "legend.fontsize": font_size - 2,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "pdf.fonttype": 42,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
    })


def save_figure(fig: Figure, filepath: str | Path) -> None:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    try: fig.savefig(filepath, bbox_inches="tight", pad_inches=0.05)
    except Exception as e: print(f"Caught exception {e} whilst saving figure to {filepath}")
    finally: plt.close(fig)


def plot_all_models_metric(
    plotting_config: dict,
    outdir: str,
    dataset_name: str,
    model_results,
    metric: Metric,
    drift_markers: dict
) -> None:
    """Cumulative prequential curve for one selected metric."""
    set_plot_style(plotting_config)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))

    for model_name, res in model_results.items():
        values = res["metric_histories"][metric]
        steps = np.arange(len(values))
        ax.plot(steps, values, label=model_name)

    _draw_drift_markers(ax, dataset_name, drift_markers)
    ax.set_xlabel("Time step", fontsize=9)
    ax.set_ylabel("Cumulative prequential " + metric.label, fontsize=9)
    ax.set_title(dataset_name, fontsize=9)
    ax.set_ylim(-0.025, 1.025)
    ax.grid(alpha=0.3)
    ax.legend(
        fontsize=7, loc="lower right", ncol=2,
        frameon=True, framealpha=0.90, borderpad=0.2,
        handlelength=1.6,
    )
    
    fig.tight_layout()
    save_figure(fig, Path(outdir) / f"{dataset_name}_{metric.suffix}_all_models.pdf")


def plot_all_models_rules(
    plotting_config: dict,
    outdir: str,
    dataset_name: str,
    model_results,
    drift_markers: dict
) -> None:
    """One figure per dataset: rule-count evolution curves (when available)."""
    set_plot_style(plotting_config)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))

    has_any = False
    for model_name, res in model_results.items():
        rules = res.get("n_rules_time", None)
        if rules is None or np.all(np.isnan(rules)):
            continue
        t = np.arange(len(rules))
        ax.plot(t, rules, label=model_name)
        has_any = True

    if not has_any:
        plt.close(fig)
        return

    _draw_drift_markers(ax, dataset_name, drift_markers)

    ax.set_xlabel("Time step", fontsize=9)
    ax.set_ylabel("Number of rules", fontsize=9)
    ax.set_title(dataset_name + " – rule evolution", fontsize=9)
    ax.grid(alpha=0.3)

    ax.legend(
        fontsize=7,
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.90,
        borderpad=0.2,
        handlelength=1.6,
    )

    fig.tight_layout()
    save_figure(fig, Path(outdir) / f"{dataset_name}_rules_all_models.pdf")


def plot_all_models_sigma_heatmap(
    plotting_config: dict,
    outdir: str,
    dataset_name,
    model_results,
    drift_markers: dict,
) -> None:
    """
    Plot rule-sigma evolution as heatmaps.

    Each row corresponds to a persistent rule ID.
    Each column corresponds to a recorded time checkpoint.

    Missing values (before rule creation or after deletion)
    are shown in white.

    All models share the same colour scale.
    """

    set_plot_style(plotting_config)

    # ---------------------------------------------------------
    # 1. Collect available sigma histories
    # ---------------------------------------------------------

    available = {
        name: result["sigma_history"]
        for name, result in model_results.items()
        if result.get("sigma_history")
    }

    if not available:
        return

    all_times = sorted({
        int(t)
        for history in available.values()
        for trajectory in history.values()
        for t, _ in trajectory
    })

    all_sigmas = np.asarray([
        float(sigma)
        for history in available.values()
        for trajectory in history.values()
        for _, sigma in trajectory
        if np.isfinite(sigma)
    ])

    if not all_times or all_sigmas.size == 0:
        return

    time_to_col = {
        t: i for i, t in enumerate(all_times)
    }

    max_rule_id = max(
        int(rule_id)
        for history in available.values()
        for rule_id in history
    )

    n_rows = max_rule_id + 1
    n_cols = len(all_times)

    # ---------------------------------------------------------
    # 2. Shared colour normalization
    # ---------------------------------------------------------

    # Start at zero, but prevent a few extreme initial
    # sigma values from dominating the entire heatmap.
    vmin = 0.0

    vmax = float(np.percentile(all_sigmas, 99.5))
    vmax = max(vmax, 1e-8)

    has_clipped_values = bool(np.max(all_sigmas) > vmax)

    norm = Normalize(
        vmin=vmin,
        vmax=vmax,
        clip=True,
    )

    # Truncate the darkest portion of magma so that
    # small positive sigmas remain distinguishable
    # from the black "no rule" background.
    base_cmap = plt.get_cmap("magma")

    cmap = ListedColormap(
        base_cmap(np.linspace(0.15, 1.0, 256))
    )

    cmap.set_bad("black")

    # ---------------------------------------------------------
    # 3. Exact checkpoint boundaries
    # ---------------------------------------------------------

    times = np.asarray(all_times, dtype=float)

    # Each column represents the snapshot recorded at
    # the end of its corresponding time interval.
    x_edges = np.concatenate(([0.0], times))

    # Row r is centred at y = r.
    y_edges = np.arange(n_rows + 1) - 0.5

    # ---------------------------------------------------------
    # 4. Figure layout
    # ---------------------------------------------------------

    n_models = len(available)

    # Increase panel height slightly if there are many IDs.
    panel_height = max(
        2.0,
        min(4.0, n_rows / 20.0),
    )

    fig_height = 0.6 + n_models * panel_height
    fig = plt.figure(
        figsize=(7.0, fig_height),
        facecolor="white",
    )

    # Dedicated column for the colour bar.
    # This avoids overlaps with subplot axes.
    gs = fig.add_gridspec(
        nrows=n_models,
        ncols=2,
        width_ratios=[1, 0.025],
        left=0.085,
        right=0.92,
        bottom=0.1,
        top=0.92,
        hspace=0.24,
        wspace=0.05,
    )

    axes = []

    for i in range(n_models):
        ax = fig.add_subplot(
            gs[i, 0],
            sharex=axes[0] if axes else None,
        )
        axes.append(ax)

    cax = fig.add_subplot(gs[:, 1])

    # ---------------------------------------------------------
    # 5. Plot heatmaps
    # ---------------------------------------------------------

    display_names = {
        "ENF_Unim_Safe": "Global Dispersion - Baseline",
        "ENF_Unim_Safe_Local": "Local Dispersion - Proposed",
    }

    mesh = None
    for ax, (model_name, history) in zip(
        axes,
        available.items(),
    ):
        # Missing values remain NaN
        sigma_matrix = np.full(
            (n_rows, n_cols),
            np.nan,
            dtype=float,
        )

        for rule_id, trajectory in history.items():
            row = int(rule_id)
            for t, sigma in trajectory:
                col = time_to_col[int(t)]
                sigma_matrix[row, col] = float(sigma)

        masked = np.ma.masked_invalid(sigma_matrix)
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            masked,
            cmap=cmap,
            norm=norm,
            shading="flat",
            rasterized=True,
        )

        # Black means no rule exists
        ax.set_facecolor("black")

        # Actual rule-ID coordinates, including gaps
        ax.set_ylim(-0.5, max_rule_id + 0.5)
        ax.set_xlim(0, times[-1])

        ax.yaxis.set_major_locator(
            MaxNLocator(
                nbins=7,
                integer=True,
            )
        )

        ax.set_ylabel("Rule ID", fontsize=9)

        ax.set_title(
            display_names.get(model_name, model_name.replace("_", " ")),
            #fontweight="semibold",
            loc="left",
            pad=8,
            x=0.5
        )

        ax.tick_params(
            axis="both",
            labelsize=8,
            direction="out",
            length=3,
        )

        # Thin, unobtrusive frame
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
            spine.set_color("0.3")

        # No gridlines over the heatmap
        ax.grid(False)

        # Draw drift annotations
        _draw_drift_markers(ax, dataset_name, drift_markers)

    # Only show x-axis labels on bottom subplot
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    # Reduce the number of x-axis ticks
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    # Format thousands as "k", e.g. 10000 -> 10k
    axes[-1].xaxis.set_major_formatter(
        FuncFormatter(
            lambda x, pos: f"{x / 1000:g}k" if x else "0"
        )
    )

    axes[-1].set_xlabel("Time step",fontsize=9,)

    # ---------------------------------------------------------
    # 6. Shared colour bar
    # ---------------------------------------------------------

    cbar = fig.colorbar(mesh, cax=cax, extend="max" if has_clipped_values else "neither")
    cbar.set_label(r"Rule dispersion $\sigma_r$", fontsize=9, labelpad=8)
    cbar.ax.tick_params(labelsize=8, length=3,)

    # Reduce the number of colour-bar labels
    cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    cbar.update_ticks()
    cbar.outline.set_linewidth(0.7)

    # ---------------------------------------------------------
    # 7. Title and export
    # ---------------------------------------------------------

    fig.suptitle(
        f"{dataset_name.replace('_', ' ')}"
        " — Rule dispersion evolution",
        y=0.97,
        ha="center"
    )


    save_figure(fig, Path(outdir) / f"{dataset_name}_sigma_heatmap.pdf")


def plot_ablation_metric(
    plotting_config: dict,
    outdir: str,
    dataset_name: str,
    curves: Dict[str, np.ndarray],
    metric: Metric,
    drift_markers: dict,
) -> None:
    set_plot_style(plotting_config)
    fig, ax = plt.subplots(figsize=(3.5, 3.2))

    for label, acc in curves.items():
        t = np.arange(len(acc))
        ax.plot(t, acc, label=label)

    _draw_drift_markers(ax, dataset_name, drift_markers, alpha=0.70)

    ax.set_xlabel("Time step", fontsize=9)
    ax.set_ylabel("Prequential " + metric.label, fontsize=9)
    ax.set_title(dataset_name, fontsize=9)
    ax.grid(alpha=0.3)

    leg = ax.legend(
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),  # abaixo do eixo
        ncol=2,
        frameon=True,
        framealpha=0.90,
        borderpad=0.25,
        handlelength=1.6,
        columnspacing=1.2,
    )

    fig.subplots_adjust(bottom=0.32)
    save_figure(fig, Path(outdir) / f"{dataset_name}_{metric.suffix}_ablation.pdf")
