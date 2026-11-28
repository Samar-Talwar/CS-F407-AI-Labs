# CS F407 Lab, Week 9 | Author: Samar Talwar | Not licensed for reuse or submission by others.
"""Matplotlib visualization utilities for warehouse RL training curves and trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from week09_reinforcement_learning.src.env import (
    DEFAULT_GOAL,
    DEFAULT_START,
    GRID_COLS,
    GRID_ROWS,
    OBSTACLES,
)


def _draw_warehouse_grid(ax: plt.Axes, title: str) -> None:
    """Render the 5x5 warehouse layout with obstacles and coordinate axes."""
    ax.set_xlim(-0.5, GRID_COLS - 0.5)
    ax.set_ylim(GRID_ROWS - 0.5, -0.5)
    ax.set_xticks(range(GRID_COLS))
    ax.set_yticks(range(GRID_ROWS))
    ax.set_xlabel("Column (c)")
    ax.set_ylabel("Row (r)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_aspect("equal")

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            is_obs = (r, c) in OBSTACLES
            face = "#334155" if is_obs else "#f8fafc"
            rect = patches.Rectangle(
                (c - 0.5, r - 0.5),
                1.0,
                1.0,
                linewidth=1.0,
                edgecolor="#94a3b8",
                facecolor=face,
            )
            ax.add_patch(rect)
            if is_obs:
                ax.text(c, r, "X", ha="center", va="center", color="#f8fafc", fontweight="bold")


def plot_training_curves(
    episodes: list[dict[str, Any]],
    moving_avg_return: list[float],
    moving_avg_success: list[float],
    window: int,
    title_prefix: str,
    out_path: Path,
    moving_avg_collision: list[float] | None = None,
) -> None:
    """Plot episode returns and moving-average success (and collision rate if provided)."""
    ep_nums = [ep["episode"] + 1 for ep in episodes]
    raw_returns = [ep["return"] for ep in episodes]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    axes[0].plot(
        ep_nums,
        raw_returns,
        color="#93c5fd",
        alpha=0.45,
        linewidth=0.8,
        label="Raw return",
    )
    axes[0].plot(
        ep_nums,
        moving_avg_return,
        color="#1d4ed8",
        linewidth=2.0,
        label=f"{window}-episode moving avg",
    )
    axes[0].set_title(f"{title_prefix}: Episode Return")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right")

    axes[1].plot(
        ep_nums,
        moving_avg_success,
        color="#15803d",
        linewidth=2.0,
        label=f"Success rate (MA-{window})",
    )
    if moving_avg_collision is not None:
        axes[1].plot(
            ep_nums,
            moving_avg_collision,
            color="#b91c1c",
            linewidth=2.0,
            linestyle="--",
            label=f"Collision rate (MA-{window})",
        )
    axes[1].set_title(f"{title_prefix}: Outcome Rates (Window={window})")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Fraction")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_single_robot_trajectory(
    trajectory: list[list[int]],
    title: str,
    out_path: Path,
    start: tuple[int, int] = DEFAULT_START,
    goal: tuple[int, int] = DEFAULT_GOAL,
) -> None:
    """Plot a single-robot trajectory on the 5x5 warehouse grid with step labels."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5), constrained_layout=True)
    _draw_warehouse_grid(ax, title=title)

    ax.text(
        start[1],
        start[0] - 0.28,
        "S",
        ha="center",
        va="center",
        color="#1d4ed8",
        fontweight="bold",
        fontsize=10,
    )
    ax.text(
        goal[1],
        goal[0] - 0.28,
        "G",
        ha="center",
        va="center",
        color="#15803d",
        fontweight="bold",
        fontsize=10,
    )

    xs = [pt[1] for pt in trajectory]
    ys = [pt[0] for pt in trajectory]
    ax.plot(xs, ys, color="#2563eb", linewidth=2.2, marker="o", markersize=7, zorder=4)

    for step_idx in range(len(trajectory) - 1):
        r0, c0 = trajectory[step_idx]
        r1, c1 = trajectory[step_idx + 1]
        if (r0, c0) != (r1, c1):
            ax.annotate(
                "",
                xy=(c1, r1),
                xytext=(c0, r0),
                arrowprops={"arrowstyle": "->", "color": "#1e40af", "lw": 1.8},
                zorder=5,
            )

    cell_steps: dict[tuple[int, int], list[int]] = {}
    for t, (r, c) in enumerate(trajectory):
        cell_steps.setdefault((r, c), []).append(t)
    for (r, c), steps in cell_steps.items():
        label = ",".join(f"t={s}" for s in steps)
        ax.text(
            c,
            r + 0.28,
            label,
            ha="center",
            va="center",
            fontsize=8,
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "#dbeafe", "edgecolor": "none"},
            zorder=6,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_two_robot_trajectories(
    trajectory_a: list[list[int]],
    trajectory_b: list[list[int]],
    title: str,
    out_path: Path,
    goal_a: tuple[int, int] = (2, 4),
    goal_b: tuple[int, int] = (2, 0),
) -> None:
    """Plot simultaneous two-robot trajectories with time labels at every step."""
    fig, ax = plt.subplots(figsize=(6.4, 6.0), constrained_layout=True)
    _draw_warehouse_grid(ax, title=title)

    ax.text(goal_b[1] - 0.34, goal_b[0] - 0.34, "SA/GB", fontsize=7.5, color="#334155")
    ax.text(goal_a[1] + 0.05, goal_a[0] - 0.34, "SB/GA", fontsize=7.5, color="#334155")

    xa = [pt[1] for pt in trajectory_a]
    ya = [pt[0] - 0.14 for pt in trajectory_a]
    xb = [pt[1] for pt in trajectory_b]
    yb = [pt[0] + 0.14 for pt in trajectory_b]

    ax.plot(
        xa,
        ya,
        color="#2563eb",
        linewidth=2.0,
        marker="o",
        markersize=6,
        label="Robot A",
        zorder=4,
    )
    ax.plot(
        xb,
        yb,
        color="#dc2626",
        linewidth=2.0,
        linestyle="--",
        marker="s",
        markersize=6,
        label="Robot B",
        zorder=4,
    )

    steps_a: dict[tuple[int, int], list[int]] = {}
    steps_b: dict[tuple[int, int], list[int]] = {}
    for t, pos in enumerate(trajectory_a):
        steps_a.setdefault((pos[0], pos[1]), []).append(t)
    for t, pos in enumerate(trajectory_b):
        steps_b.setdefault((pos[0], pos[1]), []).append(t)

    for (r, c), ts in steps_a.items():
        lbl = "A:" + ",".join(str(t) for t in ts)
        ax.text(
            c,
            r - 0.28,
            lbl,
            ha="center",
            va="center",
            fontsize=7.2,
            color="#1e3a8a",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#dbeafe", "edgecolor": "none"},
            zorder=6,
        )

    for (r, c), ts in steps_b.items():
        lbl = "B:" + ",".join(str(t) for t in ts)
        ax.text(
            c,
            r + 0.28,
            lbl,
            ha="center",
            va="center",
            fontsize=7.2,
            color="#7f1d1d",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "#fee2e2", "edgecolor": "none"},
            zorder=6,
        )

    ax.legend(loc="upper right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
