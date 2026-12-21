"""Plot the `log.jsonl` of one or more training runs.

    python -m taverngym.rl plot runs/ppo-gpu                      # -> runs/ppo-gpu/plot.png
    python -m taverngym.rl plot runs/ppo-gpu runs/ppo-gpu2 --out compare.png
    python -m taverngym.rl plot runs/ppo-gpu --watch 60           # a window, redrawn every 60 s

PPO runs get eight panels, one measure each against the iteration: the evaluation against the
scripted bots (mean placement with the bot's 4.5 marked, top-4 and first-place rates), the
mean placement of the training episodes, policy entropy, approximate KL, the value head's
explained variance, the seconds per iteration, and the minion moves and Freeze presses per
turn of the training episodes. Behaviour-cloning runs get their loss,
accuracy and placement. Several runs share the panels, one colour per run in the order given.
The noisy per-iteration measures are smoothed with a rolling mean over `--smooth` iterations.
Needs matplotlib (`pip install matplotlib`).
"""

import json
import time
from pathlib import Path

import numpy as np

# Categorical slots in fixed order (validated default palette), then text and grid inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BOT_PLACEMENT = 4.5

# (key, title, smooth, y limits or None, reference line or None)
PPO_PANELS = [
    ("eval_mean_placement", "Eval: mean placement vs bots (lower is better)", False, None,
     (BOT_PLACEMENT, "scripted bot 4.5")),
    ("eval_top4", "Eval: top-4 rate", False, (0, 1), (0.5, "bot 0.5")),
    ("eval_first", "Eval: first-place rate", False, None, (0.125, "bot 0.125")),
    ("mean_placement", "Training episodes: mean placement", True, None,
     (BOT_PLACEMENT, "bot 4.5")),
    ("entropy", "Policy entropy", True, None, None),
    ("kl", "Approx. KL per update", True, None, None),
    ("explained_var", "Value: explained variance", True, None, None),
    ("iter_s", "Seconds per iteration (rollout + update)", True, None, None),
    ("moves_per_turn", "Training: minion moves per turn", True, None, None),
    ("freezes_per_turn", "Training: Freeze presses per turn", True, None, None),
]
BC_PANELS = [
    ("loss", "Imitation loss", True, None, None),
    ("acc", "Accuracy vs the bot's action", True, (0, 1), None),
    ("mean_placement", "Training episodes: mean placement", True, None,
     (BOT_PLACEMENT, "bot 4.5")),
    ("beta", "Beta (share of bot-driven steps)", False, (0, 1), None),
]
REPLAY_PANELS = [
    ("train_loss", "Train loss", False, None, None),
    ("val_loss", "Validation loss", False, None, None),
    ("train_acc", "Train accuracy", False, (0, 1), None),
    ("val_acc", "Validation accuracy", False, (0, 1), None),
]


def read_log(run):
    """The records of `run` (a run directory or a log.jsonl), skipping a partly written
    last line; records of an earlier run in the same directory that a resume repeated are
    replaced by the later ones."""
    path = Path(run)
    if path.is_dir():
        path = path / "log.jsonl"
    by_x = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        x = rec.get("iter", rec.get("epoch"))
        if x is None:
            continue
        if "rollout_s" in rec and "update_s" in rec:
            rec["iter_s"] = rec["rollout_s"] + rec["update_s"]
        by_x[x] = rec
    return [by_x[x] for x in sorted(by_x)]


def series(recs, key, smooth=1):
    """(x, y) of the records that have `key`; with `smooth` > 1 a trailing rolling mean."""
    pts = [(r.get("iter", r.get("epoch")), r[key]) for r in recs
           if r.get(key) is not None and np.isfinite(r[key])]
    if not pts:
        return np.array([]), np.array([])
    x, y = map(np.asarray, zip(*pts))
    if smooth > 1 and len(y) > 1:
        c = np.cumsum(np.insert(y.astype(float), 0, 0.0))
        k = np.minimum(np.arange(1, len(y) + 1), smooth)
        y = (c[1:] - c[np.arange(len(y)) + 1 - k]) / k
    return x, y


def _panels(recs_by_run):
    keys = set().union(*(r.keys() for recs in recs_by_run for r in recs)) if recs_by_run else set()
    if "eval_mean_placement" in keys or "pi_loss" in keys:
        return PPO_PANELS
    if "val_acc" in keys:
        return REPLAY_PANELS
    return BC_PANELS


def draw(fig, runs, smooth=20):
    """Draw the panels of `runs` (paths) on `fig`; returns the axes."""
    recs_by_run = [read_log(r) for r in runs]
    panels = _panels(recs_by_run)
    fig.clear()
    fig.patch.set_facecolor(SURFACE)
    ncols = 5 if len(panels) > 8 else 4 if len(panels) > 4 else 2
    nrows = -(-len(panels) // ncols)
    axes = fig.subplots(nrows, ncols, squeeze=False).ravel()
    names = [Path(r).name if Path(r).is_dir() else Path(r).parent.name for r in runs]
    for ax, (key, title, smoothed, ylim, ref) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT, pad=8)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
        has_data = False
        for i, recs in enumerate(recs_by_run):
            x, y = series(recs, key, smooth if smoothed else 1)
            if not len(x):
                continue
            has_data = True
            color = SERIES[i % len(SERIES)]
            ax.plot(x, y, color=color, linewidth=2 if len(x) <= 200 else 1.25,
                    solid_capstyle="round", label=names[i])
            if not smoothed and len(x) <= 60:
                ax.plot(x, y, "o", color=color, markersize=4, markeredgecolor=SURFACE,
                        markeredgewidth=1)
            if len(runs) == 1:  # the last value; with several runs the labels would collide
                ax.annotate(f"{y[-1]:.3g}", (x[-1], y[-1]), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=8, color=TEXT)
        if ref is not None and has_data:
            ax.axhline(ref[0], color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate(ref[1], (0, ref[0]), xycoords=("axes fraction", "data"),
                        xytext=(2, 3), textcoords="offset points", fontsize=8, color=TEXT_2)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if not has_data:
            msg = "no evaluation yet (--eval-every)" if key.startswith("eval") else "no data yet"
            ax.text(0.5, 0.5, msg, transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color=TEXT_2)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    xlabel = "epoch" if panels is REPLAY_PANELS else "iteration"
    for ax in axes[(nrows - 1) * ncols:]:
        ax.set_xlabel(xlabel, fontsize=9, color=TEXT_2)
    last = [recs[-1] if recs else {} for recs in recs_by_run]
    status = "   ".join(
        f"{n}: {xlabel} {r.get('iter', r.get('epoch', 0))}, {r.get('elapsed_s', 0) / 3600:.1f} h"
        + (f", best eval {r['eval_best']:.3f}" if r.get("eval_best") is not None else "")
        for n, r in zip(names, last))
    fig.suptitle(status, x=0.01, ha="left", fontsize=10, color=TEXT)
    if len(runs) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, ncols=len(runs))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return axes


def plot(runs, out=None, smooth=20, watch=0):
    """Save the figure to `out` (default: plot.png in the first run), or with `watch` > 0
    show it in a window redrawn every `watch` seconds until the window is closed."""
    try:
        import matplotlib
    except ImportError as e:
        raise SystemExit("plot needs matplotlib: pip install matplotlib") from e
    if not watch:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(16, 7.5))
    if not watch:
        draw(fig, runs, smooth)
        first = Path(runs[0])
        out = Path(out) if out else (first if first.is_dir() else first.parent) / "plot.png"
        fig.savefig(out, dpi=150, facecolor=SURFACE)
        print(f"wrote {out}")
        return out
    plt.ion()
    while plt.fignum_exists(fig.number):
        draw(fig, runs, smooth)
        fig.canvas.draw_idle()
        if out:
            fig.savefig(out, dpi=150, facecolor=SURFACE)
        t = time.time()
        while time.time() - t < watch and plt.fignum_exists(fig.number):
            plt.pause(0.5)
    return out
