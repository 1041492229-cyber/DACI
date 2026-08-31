"""Render the publication figure for the DACI framework."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, RegularPolygon


PDF_NAME = "Fig1_DACI_framework.pdf"
PNG_NAME = "Fig1_DACI_framework.png"

INK = "#23364A"
MUTED = "#55677A"
LINE = "#5B6F82"
BLUE = "#3C6E97"
BLUE_FILL = "#F5F8FB"
BLUE_WASH = "#EDF5FA"
VIOLET = "#6255A5"
VIOLET_FILL = "#FAF9FD"
GREEN = "#23784F"
GREEN_FILL = "#F2FAF5"
RED = "#9A5151"
RED_FILL = "#FFF7F7"


def add_box(
    ax,
    x,
    y,
    width,
    height,
    text,
    *,
    facecolor="white",
    edgecolor=LINE,
    fontsize=7.2,
    weight="normal",
    textcolor=INK,
    linewidth=0.8,
    rounding=0.25,
    zorder=2,
):
    """Draw one labelled panel in the normalized figure coordinate system."""
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.18,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=textcolor,
        linespacing=1.22,
        zorder=zorder + 1,
    )
    return patch


def add_frame(ax, x, y, width, height, label, color, fill="white", *, dashed=False):
    """Draw a labelled rectangular frame used to group one method stage."""
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=fill,
        edgecolor=color,
        linewidth=0.8,
        linestyle=(0, (3, 2)) if dashed else "solid",
        zorder=0,
    )
    ax.add_patch(patch)
    # Reserve enough width for long stage labels after manuscript rotation.
    label_width = max(9.0, 0.85 * len(label))
    add_box(
        ax,
        x + 1.1,
        y + height - 1.15,
        label_width,
        1.3,
        label,
        facecolor="white" if not dashed else color,
        edgecolor="white" if not dashed else color,
        fontsize=5.8,
        weight="bold",
        textcolor=color if not dashed else "white",
        linewidth=0,
        rounding=0.0,
        zorder=3,
    )
    return patch


def add_arrow(ax, start, end, *, color=LINE, linewidth=1.0, style="arc3,rad=0"):
    """Draw a directional connector without changing box geometry."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=linewidth,
        color=color,
        connectionstyle=style,
        zorder=4,
    )
    ax.add_patch(arrow)
    return arrow


def add_content_panel(
    ax,
    x,
    y,
    width,
    height,
    heading,
    detail,
    *,
    criterion=None,
    color=INK,
    edgecolor="#9BAFC2",
    facecolor="white",
):
    """Draw a compact panel with separate typographic levels for method content."""
    add_box(
        ax,
        x,
        y,
        width,
        height,
        "",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.55,
        rounding=0.0,
    )
    center_x = x + width / 2
    if criterion is None:
        ax.text(
            center_x,
            y + height * 0.64,
            heading,
            ha="center",
            va="center",
            fontsize=5.8,
            fontweight="semibold",
            color=color,
            linespacing=1.04,
            zorder=3,
        )
        ax.text(
            center_x,
            y + height * 0.31,
            detail,
            ha="center",
            va="center",
            fontsize=4.6,
            color=MUTED,
            linespacing=1.08,
            zorder=3,
        )
        return

    ax.text(
        center_x,
        y + height * 0.76,
        heading,
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="semibold",
        color=color,
        zorder=3,
    )
    ax.text(
        center_x,
        y + height * 0.48,
        detail,
        ha="center",
        va="center",
        fontsize=4.6,
        color=MUTED,
        linespacing=1.08,
        zorder=3,
    )
    ax.text(
        center_x,
        y + height * 0.18,
        criterion,
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="semibold",
        color=color,
        zorder=3,
    )


def draw_inputs(ax):
    add_frame(ax, 2.0, 69.1, 96.0, 10.3, "REQUIRED INPUTS", BLUE, BLUE_FILL)
    panels = [
        ("Labelled dataset $\\mathcal{D}$", "images and bounding-\nbox labels"),
        ("Spatial units $U$", "associated image\nsets $\\mathcal{X}_i$"),
        ("Feature classes $\\mathcal{F}$", "countable target\nelements"),
        ("Detector set $\\mathcal{M}$", "diverse model\narchitectures"),
        ("$\\mathcal{W}$ and thresholds", "weight schemes;\nL1--L3 criteria"),
    ]
    for index, (heading, detail) in enumerate(panels):
        x = 2.9 + 19.1 * index
        add_content_panel(ax, x, 70.7, 17.8, 7.2, heading, detail)


def draw_detector_loop(ax):
    add_frame(ax, 2.0, 49.2, 96.0, 13.1, "FOR EACH $M_\\ell \\in \\mathcal{M}$", BLUE, BLUE_WASH, dashed=True)
    ax.text(
        33.0,
        60.8,
        "Train under the matched protocol and construct detector-specific evidence",
        ha="left",
        va="center",
        fontsize=6.5,
        fontweight="semibold",
        color=INK,
    )
    panels = [
        ("Train and evaluate $M_\\ell$", "held-out detection\nassessment"),
        ("Detect and count $c_{i,j,\\ell}$", "post-NMS; score\n$\\geq \\tau_{\\mathrm{conf}}$"),
        ("Normalize $\\widetilde{R}_{i,j,\\ell}$", "Min--Max within each\nfeature-detector pair"),
        ("Derive EWM weights $\\omega_{j,\\ell}$", "Eqs. (3)--(6)"),
        ("Compute $I_{i,\\ell}$ and $r_{\\ell,s}$", "EWM and alternative\nweight schemes"),
    ]
    for index, (heading, detail) in enumerate(panels):
        x = 2.9 + 19.1 * index
        add_content_panel(ax, x, 50.4, 17.8, 7.4, heading, detail)


def draw_composite_index(ax):
    add_box(
        ax,
        23.5,
        37.3,
        53.0,
        5.3,
        "Detector-specific composite index  $I_{i,\\ell}=100\\sum_{j=1}^{K}\\omega_{j,\\ell}\\widetilde{R}_{i,j,\\ell}$",
        facecolor="#EEF6FC",
        edgecolor=BLUE,
        fontsize=6.8,
        weight="semibold",
        linewidth=0.8,
        rounding=0.0,
    )


def draw_triple_robustness_protocol(ax):
    add_frame(ax, 2.0, 17.2, 96.0, 10.4, "TRIPLE-ROBUSTNESS PROTOCOL", VIOLET, VIOLET_FILL)
    panels = [
        (
            "L1. Weight sensitivity",
            "Compare all $S$ schemes\nwithin each detector.",
            "$\\min_{\\ell}\\tau^{\\min}_{\\ell}\\geq\\tau^{*}_{L1}$",
        ),
        (
            "L2. Weight convergence",
            "Compare EWM feature weights\nacross detectors.",
            "$\\max_j\\Delta\\omega_j\\leq\\Delta\\omega^{*}_{L2}$",
        ),
        (
            "L3. Ranking consistency",
            "Compare EWM rankings\nacross detector pairs.",
            "$\\min_{p<q}\\rho_{p,q}\\geq\\rho^{*}_{L3}$",
        ),
    ]
    for index, (heading, detail, criterion) in enumerate(panels):
        x = 3.0 + 31.3 * index
        add_content_panel(
            ax,
            x,
            18.0,
            30.5,
            8.8,
            heading,
            detail,
            criterion=criterion,
            color=INK,
            edgecolor="#A59DD2",
        )


def draw_protocol_decision(ax):
    diamond = RegularPolygon(
        (50, 4.9),
        numVertices=4,
        radius=3.6,
        orientation=0,
        facecolor="#EEF2F6",
        edgecolor=LINE,
        linewidth=0.8,
        zorder=2,
    )
    ax.add_patch(diamond)
    ax.text(
        50,
        4.9,
        "All L1--L3\ncriteria\nsatisfied?",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="semibold",
        color=INK,
        linespacing=1.08,
        zorder=3,
    )
    add_content_panel(
        ax,
        2.0,
        1.0,
        42.5,
        3.8,
        "Protocol not satisfied",
        "Report the failing layer; diagnose sensitivity\nin data, detectors, features, or weighting.",
        color="#653333",
        edgecolor=RED,
        facecolor=RED_FILL,
    )
    add_content_panel(
        ax,
        55.5,
        1.0,
        42.5,
        3.8,
        "Protocol satisfied",
        "Qualify reported indices and rankings as robust\nunder the specified protocol.",
        color="#164D34",
        edgecolor=GREEN,
        facecolor=GREEN_FILL,
    )
    add_arrow(ax, (50, 17.2), (50, 9.0), color=VIOLET, linewidth=0.9)
    add_arrow(ax, (47.35, 2.2), (44.5, 2.6), color=RED, linewidth=0.75)
    add_arrow(ax, (52.65, 2.2), (55.5, 2.6), color=GREEN, linewidth=0.75)


def build_figure(output_dir: Path | str, dpi: int = 600) -> tuple[Path, Path]:
    """Write the DACI framework as a vector PDF and a high-resolution PNG."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "axes.unicode_minus": False,
        }
    )
    # The expanded panels and restrained connector spacing are designed for
    # 90-degree page placement while preserving the manuscript text width.
    fig, ax = plt.subplots(figsize=(7.1, 6.2))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 86)
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])

    ax.text(
        2.0,
        85.0,
        "Detector-Agnostic Composite Index (DACI) Framework",
        ha="left",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        2.0,
        82.0,
        "Multi-detector feature extraction, composite-index construction, and protocol-based robustness assessment",
        ha="left",
        va="center",
        fontsize=5.5,
        color=MUTED,
    )
    add_box(
        ax,
        89.5,
        83.6,
        8.5,
        1.6,
        "METHODS FIGURE",
        facecolor="#F7F9FB",
        edgecolor="#A6B7C8",
        fontsize=4.4,
        weight="bold",
        textcolor=INK,
        linewidth=0.5,
        rounding=0.0,
    )
    ax.plot([2.0, 98.0], [80.4, 80.4], color=INK, linewidth=0.8, zorder=1)

    draw_inputs(ax)
    add_arrow(ax, (50, 69.1), (50, 62.9), color=BLUE, linewidth=0.9)
    draw_detector_loop(ax)
    add_arrow(ax, (50, 49.2), (50, 42.8), color=BLUE, linewidth=0.9)
    draw_composite_index(ax)
    add_arrow(ax, (50, 37.3), (50, 28.6), color=BLUE, linewidth=0.9)
    draw_triple_robustness_protocol(ax)
    draw_protocol_decision(ax)

    pdf_path = output_dir / PDF_NAME
    png_path = output_dir / PNG_NAME
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight", pad_inches=0)
    fig.savefig(png_path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return pdf_path, png_path


if __name__ == "__main__":
    build_figure(Path("latex/manchu_paper/figures"))
