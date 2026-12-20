"""Part 4 - Figures.

Every detector keeps one colour, marker and line style in every figure (colour
follows the entity, never its rank). Learned/compared detectors take the validated
categorical slots in fixed order; optimal references (bit-wise MAP, joint ML) and
exact theory are drawn dashed/dotted in neutral ink so they read as bounds, not
competitors. Identity never relies on colour alone: markers + line styles + legend.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#8a8984"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

STYLES: dict[str, dict] = {
    "SIC": dict(color=SERIES[0], marker="o", ls="-"),
    "NeuroWave AxisNet": dict(color=SERIES[1], marker="s", ls="-"),
    "DeepSIC (Option B)": dict(color=SERIES[2], marker="^", ls="-"),
    "DNN-MLP 2x64 (spec)": dict(color=SERIES[3], marker="v", ls="-"),
    "DNN-MLP 3x256": dict(color=SERIES[4], marker="D", ls="-"),
    "AxisNet w/o Fourier": dict(color=SERIES[5], marker="P", ls="-"),
    "Joint ML": dict(color=SERIES[6], marker="", ls="--"),
    "DNN no-CSI": dict(color=SERIES[7], marker="X", ls="-"),
    "Bitwise MAP": dict(color=INK_2, marker="", ls="--"),
    # variants of the same detector in robustness studies: reference vs changed condition
    "NeuroWave AxisNet (trained 0-60 dB)": dict(color=SERIES[1], marker="s", ls="-"),
    "NeuroWave AxisNet (trained 20-30 dB)": dict(color=SERIES[2], marker="D", ls="-"),
    "NeuroWave AxisNet (trained on Rayleigh)": dict(color=SERIES[1], marker="s", ls="-"),
    "NeuroWave AxisNet (trained with perfect CSI)": dict(color=SERIES[1], marker="s", ls="-"),
    "NeuroWave AxisNet (trained with LS CSI)": dict(color=SERIES[2], marker="D", ls="-"),
    "theory": dict(color=INK, marker="", ls=":"),
}
_FALLBACK = [dict(color=c, marker=m, ls="-") for c, m in zip(SERIES, "osv^DPXh")]


def style_for(name: str, i: int = 0) -> dict:
    """Deterministic colour/marker/line-style for a detector name (stable across figures)."""
    if name in STYLES:
        return STYLES[name]
    for key, st in STYLES.items():          # variants such as "NeuroWave AxisNet [ls1]"
        if name.startswith(key):
            return st
    return _FALLBACK[i % len(_FALLBACK)]


def apply_style() -> None:
    """Apply the shared figure style (colours, grids, fonts) to matplotlib rcParams."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_3, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 8.5, "font.size": 9.5,
        "lines.linewidth": 1.6, "lines.markersize": 5.0, "figure.dpi": 110, "savefig.dpi": 160,
    })


def _draw(ax, x, y, name, i, **over):
    """Draw one detector curve on a log-y axis, masking non-positive BER values."""
    st = dict(style_for(name, i))
    st.update(over)
    y = np.asarray(y, dtype=float)
    y = np.where(y > 0, y, np.nan)              # zero-error points cannot be drawn on a log axis
    marker = st.pop("marker")
    ls = st.pop("ls")
    ax.semilogy(x, y, ls=ls, marker=marker or None, markeredgecolor=SURFACE, markeredgewidth=0.8,
                label=name, **st)


def plot_ber_curves(results: dict, path: str | Path, title: str, order: list[str] | None = None,
                    theory: dict | None = None, ylim=(1e-5, 0.6), note: str | None = None,
                    shade: tuple | None = None) -> None:
    """Two panels (User 1 | User 2) of BER vs SNR.

    ``theory`` = {"label": {"snr_db": [...], "ber1": [...], "ber2": [...]}} - exact curves
    drawn as thin dotted lines (e.g. "SIC (exact)").
    """
    apply_style()
    names = order or list(results["detectors"])
    snr = np.asarray(results["snr_db"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    for u, ax in enumerate(axes, start=1):
        for i, name in enumerate(names):
            if name in results["detectors"]:
                _draw(ax, snr, results["detectors"][name][f"ber{u}"], name, i)
        theory_ls = [":", (0, (6, 2, 1, 2)), (0, (2, 4))]
        for j, (label, th) in enumerate((theory or {}).items()):
            ax.semilogy(th["snr_db"], th[f"ber{u}"], color=INK if j < 2 else INK_2,
                        ls=theory_ls[j % len(theory_ls)], lw=1.1, label=label)
        if shade:                                   # (x0, x1, label), e.g. a training SNR band
            ax.axvspan(shade[0], shade[1], color=GRID, alpha=0.6, lw=0, zorder=0)
            ax.annotate(shade[2], ((shade[0] + shade[1]) / 2, 0.03), xycoords=("data", "axes fraction"),
                        ha="center", color=INK_2, fontsize=8)
        ax.set_xlabel("SNR = 10 log10(P / sigma^2)  [dB]")
        ax.set_title(f"User {u} ({'weak, 64-QAM' if u == 1 else 'strong, 256-QAM'})"
                     if results["config"]["m1"] == 64 else f"User {u}")
        ax.set_ylim(*ylim)
        if ylim[1] / ylim[0] < 100:                 # short log range: label 2x, 3x, 5x ticks too
            from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(snr.min(), snr.max())
    axes[0].set_ylabel("Bit error rate")
    fig.suptitle(title, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = min(len(labels), 5)
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))
    if note:
        rows = -(-len(labels) // ncol)
        fig.text(0.5, -0.035 - 0.055 * rows, note, ha="center", va="top", color=INK_2, fontsize=8.5)
    _save(fig, path)


def plot_constellations(panels: list[dict], path: str | Path, title: str, figsize=None,
                        shared_legend: bool = False) -> None:
    """Scatter panels: each dict has points (complex), optional 'cloud' (complex
    received samples), 'thresholds' (vertical/horizontal decision lines), 'title',
    'groups' (coloured point sets with labels) and 'highlight' (marked points)."""
    from matplotlib.ticker import MaxNLocator

    apply_style()
    fig, axes = plt.subplots(1, len(panels), figsize=figsize or (4.1 * len(panels), 4.3))
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, panels):
        ax.grid(False)
        if "cloud" in p:
            c = p["cloud"]
            ax.scatter(c.real, c.imag, s=1.0, color=SERIES[0], alpha=0.25, linewidths=0, rasterized=True)
        for t in p.get("thresholds", []):
            ax.axvline(t, color=SERIES[7], lw=0.7, alpha=0.8)
            ax.axhline(t, color=SERIES[7], lw=0.7, alpha=0.8)
        pts = p["points"]
        ax.scatter(pts.real, pts.imag, s=p.get("size", 6), color=p.get("color", INK), linewidths=0, zorder=3)
        for g in p.get("groups", []):        # coloured point groups, e.g. one 256-QAM cloud each
            gp = g["points"]
            ax.scatter(gp.real, gp.imag, s=g.get("size", 8), marker=g.get("marker", "o"),
                       facecolors=g.get("face", g["color"]), edgecolors=g["color"], linewidths=0.8,
                       label=g.get("label"), zorder=3)
        if "highlight" in p:
            h = p["highlight"]
            ax.scatter(h.real, h.imag, s=40, marker="X", color=INK, linewidths=0, zorder=5,
                       label=p.get("highlight_label"))
        lo, hi = p.get("range", (-p.get("lim", 1.6), p.get("lim", 1.6)))
        ax.set_xlim(*p.get("xrange", (lo, hi)))
        ax.set_ylim(*p.get("yrange", (lo, hi)))
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if (p.get("groups") or p.get("highlight_label")) and not shared_legend:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
        ax.set_title(p.get("title", ""), fontsize=10)
        ax.set_xlabel("In-phase")
        ax.set_ylabel("Quadrature")
    fig.suptitle(title, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    if shared_legend:
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=len(lab), bbox_to_anchor=(0.5, -0.06))
    _save(fig, path)


def plot_lines(series: list[dict], path: str | Path, title: str, xlabel: str, ylabel: str,
               logy: bool = False, vlines: list[tuple] | None = None, ylim=None,
               figsize=(6.4, 4.2), legend_loc="best", legend_anchor=None) -> None:
    """Generic line chart; each series dict: x, y, name (+ optional style overrides)."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    for i, s in enumerate(series):
        st = dict(style_for(s["name"], i))
        st.update(s.get("style", {}))
        marker, ls = st.pop("marker"), st.pop("ls")
        fn = ax.semilogy if logy else ax.plot
        fn(s["x"], s["y"], ls=ls, marker=marker or None, markeredgecolor=SURFACE, markeredgewidth=0.8,
           label=s["name"], **st)
    for v in vlines or []:
        x, label = v[0], v[1]
        side = v[2] if len(v) > 2 else "right"          # which side of the line the label sits
        ax.axvline(x, color=INK_3, lw=0.9, ls=(0, (4, 3)))
        ax.annotate(label, (x, 0.5), xycoords=("data", "axes fraction"),
                    xytext=(3 if side == "right" else -3, 0), textcoords="offset points", color=INK_2,
                    fontsize=8, rotation=90, va="center", ha="left" if side == "right" else "right")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc=legend_loc, bbox_to_anchor=legend_anchor)
    fig.tight_layout()
    _save(fig, path)


def plot_training_histories(histories: dict[str, dict], path: str | Path, title: str) -> None:
    """Validation loss and validation BER (User 1, User 2) per epoch for several models."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for i, (name, h) in enumerate(histories.items()):
        st = dict(style_for(name, i))
        st.pop("ls")
        marker = st.pop("marker") or "o"
        ep = h["epoch"]
        axes[0].plot(ep, h["train_loss"], ls=":", marker=None, **st)
        axes[0].plot(ep, h["val_loss"], ls="-", marker=marker, markeredgecolor=SURFACE, label=name, **st)
        axes[1].plot(ep, h["val_ber1"], ls="-", marker=marker, markeredgecolor=SURFACE, label=name, **st)
        axes[2].plot(ep, h["val_ber2"], ls="-", marker=marker, markeredgecolor=SURFACE, label=name, **st)
    axes[0].set_title("Loss (solid: validation, dotted: training)")
    axes[0].set_ylabel("Summed binary cross-entropy [nats / symbol]")
    axes[1].set_title("Validation BER - User 1 (SNR-averaged)")
    axes[2].set_title("Validation BER - User 2 (SNR-averaged)")
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[0].legend()
    fig.suptitle(title, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    _save(fig, path)


def _save(fig, path) -> None:
    """Save a figure tight-cropped to path and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_line_grid(panels: list[dict], ncols: int, path: str | Path, title: str, xlabel: str, ylabel: str,
                   logy: bool = True, ylim=None, vlines: list[tuple] | None = None, panel_size=(5.2, 3.6),
                   logx: bool = False, invert_x: bool = False) -> None:
    """Grid of line charts sharing axes and one legend. Each panel: {"title", "series": [...]}
    with series dicts as in ``plot_lines``."""
    apply_style()
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, panel in zip(axes.ravel(), panels):
        for i, s in enumerate(panel["series"]):
            st = dict(style_for(s["name"], i))
            st.update(s.get("style", {}))
            marker, ls = st.pop("marker"), st.pop("ls")
            fn = ax.semilogy if logy else ax.plot
            fn(s["x"], s["y"], ls=ls, marker=marker or None, markeredgecolor=SURFACE, markeredgewidth=0.8,
               label=s["name"], **st)
        for v in vlines or []:
            ax.axvline(v[0], color=INK_3, lw=0.9, ls=(0, (4, 3)))
            ax.annotate(v[1], (v[0], 0.04), xycoords=("data", "axes fraction"), xytext=(-3, 0),
                        textcoords="offset points", color=INK_2, fontsize=7.5, rotation=90, ha="right", va="bottom")
        if ylim:
            ax.set_ylim(*ylim)
        if logx:
            ax.set_xscale("log")
        ax.set_title(panel.get("title", ""), fontsize=10)
    if invert_x:
        axes[0, 0].invert_xaxis()
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=1.05, fontsize=12, fontweight="semibold")
    fig.tight_layout()
    _save(fig, path)
