"""Generate an Elsevier-style architecture flowchart for FuzzyThink (E004)
using the mpl-flowchart-skill FlowchartCanvas engine.
"""

import sys
from pathlib import Path

sys.path.insert(0, "/tmp/mpl-flowchart-skill")

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scripts.engine import FlowchartCanvas

# Classic restrained Elsevier journal palette (high contrast, print-safe)
ELSEVIER_THEME = {
    "canvas_bg": "#FFFFFF",
    "neutral": {
        "bg": "#F7F8FA",
        "border": "#374151",
        "text": "#111827",
        "card_bg": "#FFFFFF",
        "card_border": "#4B5563",
        "tint": "#EDF2F7",
    },
    "steel": {
        "bg": "#F0F5FA",
        "border": "#1F4E79",
        "text": "#163A5F",
        "card_bg": "#FFFFFF",
        "card_border": "#1F4E79",
        "tint": "#DCE8F5",
    },
    "slate": {
        "bg": "#F4F5F8",
        "border": "#3B526B",
        "text": "#25364A",
        "card_bg": "#FFFFFF",
        "card_border": "#3B526B",
        "tint": "#E2E8F0",
    },
    "sage": {
        "bg": "#EFF7F2",
        "border": "#2D6A4F",
        "text": "#1B4332",
        "card_bg": "#FFFFFF",
        "card_border": "#2D6A4F",
        "tint": "#D8EFE2",
    },
    "amber": {
        "bg": "#FDF5F0",
        "border": "#A64B2A",
        "text": "#7C3319",
        "card_bg": "#FFFFFF",
        "card_border": "#A64B2A",
        "tint": "#F8E3D6",
    },
}


def draw_diamond(canvas, cx, cy, rx, ry, text, fc="#FFFDF5", ec="#92400E", tc="#78350F", lw=1.05, fs=7.1, z=4):
    """Draw a classic Elsevier flowchart decision diamond."""
    pts = [(cx, cy + ry), (cx + rx, cy), (cx, cy - ry), (cx - rx, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    canvas.ax.add_patch(poly)
    canvas.ax.text(
        cx, cy, text,
        ha="center", va="center", linespacing=1.22,
        fontsize=fs, fontweight="bold", color=tc, zorder=z + 2,
    )


def draw_terminal(canvas, x, y, w, h, title, subtitle=None, palette="neutral", z=4):
    """Draw a classic stadium/pill start or end terminal node."""
    fc = canvas.get_color(palette, "tint")
    ec = canvas.get_color(palette, "border")
    tc = canvas.get_color(palette, "text")
    canvas.rbox(x, y, w, h, fc=fc, ec=ec, lw=1.15, rad=h / 2.0, shadow=False, z=z)
    if subtitle:
        canvas.ax.text(x + w / 2, y + h / 2 + 0.72, title, ha="center", va="center",
                       fontsize=8.2, fontweight="bold", color=tc, zorder=z + 2)
        canvas.ax.text(x + w / 2, y + h / 2 - 0.78, subtitle, ha="center", va="center",
                       fontsize=6.9, color="#333333", zorder=z + 2)
    else:
        canvas.ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                       fontsize=8.2, fontweight="bold", color=tc, zorder=z + 2)


def draw_label_pill(canvas, x, y, text, fc="#FFFFFF", ec="none", tc="#222222", fs=6.7, weight="bold", z=6):
    """Clean inline arrow label with crisp pill background."""
    canvas.ax.text(
        x, y, text,
        ha="center", va="center",
        fontsize=fs, fontweight=weight, color=tc, zorder=z,
        bbox=dict(boxstyle="round,pad=0.18", fc=fc, ec=ec, lw=0.6),
    )


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "stixsans",
    })

    # Wide double-column Elsevier figure (110 x 38 data units)
    canvas = FlowchartCanvas(
        figsize=(16.5, 5.7),
        xlim=(0, 110),
        ylim=(0, 38),
        aspect="equal",
        theme=ELSEVIER_THEME,
        background="theme",
    )

    ink = "#222222"
    sage_c = "#2D6A4F"
    amber_c = "#A64B2A"
    steel_c = "#1F4E79"
    slate_c = "#3B526B"
    ah = dict(hl=0.28, hw=0.17)  # Refined Elsevier arrowheads

    # =========================================================================
    # INPUT TERMINAL (Left)
    # =========================================================================
    draw_terminal(canvas, 0.7, 16.5, 8.0, 5.2, "User Query", r"$q$", palette="neutral")

    # =========================================================================
    # STAGE 1: System 1 Signal Extraction (x: 11.2 .. 32.0, y: 2.5 .. 35.5)
    # =========================================================================
    canvas.stage_container(
        11.2, 2.5, 20.8, 33.0,
        title="1. System 1 Signal Extraction",
        palette="steel", ls="--", lw=1.05, rad=0.55,
    )

    canvas.card(
        12.7, 25.0, 17.8, 6.6,
        title="Lexical Complexity (C)",
        formula=r"$0.40\tilde{f}_1 + 0.35\tilde{f}_2 + 0.25\tilde{f}_{\mathrm{latex}}$",
        subtitle="Calibrated p05–p95 norm (< 0.1 ms)",
        palette="steel", shadow=False, rad=0.3, lw=0.9,
    )

    canvas.card(
        12.7, 15.1, 17.8, 7.2,
        title=r"Draft & Entropy ($U_{\mathrm{draft}}$)",
        formula=r"$U_{\mathrm{draft}} = 0.5\tilde{H}_{\mathrm{mean}} + 0.5\tilde{H}_{\mathrm{max}}$",
        subtitle="Qwen3 /no_think (k = 32, top-20 logprob)",
        palette="steel", shadow=False, rad=0.3, lw=0.9,
    )

    canvas.card(
        12.7, 4.8, 17.8, 6.8,
        title="3-Tier Domain Risk (R)",
        formula=r"$\mathrm{Low}\,(0.1\text{–}0.55) \mid \mathrm{Med}\,(0.7) \mid \mathrm{High}\,(0.9\text{–}1.0)$",
        subtitle="Fact/Sci | Word Math | Symbolic/Code",
        palette="steel", shadow=False, rad=0.3, lw=0.9,
    )

    # Orthogonal distribution bus: Query -> Stage 1
    bus_x = 9.9
    canvas.ax.plot([8.7, bus_x], [19.1, 19.1], color=ink, lw=1.0, zorder=4)
    canvas.ax.plot([bus_x, bus_x], [8.2, 28.3], color=ink, lw=1.0, zorder=4)
    canvas.arrow(bus_x, 28.3, 12.7, 28.3, col=ink, lw=1.0, **ah)
    canvas.arrow(bus_x, 18.7, 12.7, 18.7, col=ink, lw=1.0, **ah)
    canvas.arrow(bus_x, 8.2, 12.7, 8.2, col=ink, lw=1.0, **ah)

    # =========================================================================
    # STAGE 2: Mamdani FIS Controller (x: 37.0 .. 54.0, y: 5.5 .. 33.2)
    # =========================================================================
    canvas.stage_container(
        37.0, 5.5, 17.0, 27.7,
        title="2. Mamdani FIS (E004)",
        palette="slate", ls="--", lw=1.05, rad=0.55,
    )

    canvas.card(
        38.4, 23.6, 14.2, 5.6,
        title="Fuzzification",
        formula=r"$\mu_C(C),\,\mu_U(U),\,\mu_R(R)$",
        subtitle="3×3×3 linguistic terms",
        palette="slate", shadow=False, rad=0.3, lw=0.9,
    )

    canvas.card(
        38.4, 15.4, 14.2, 5.8,
        title="27-Rule Mamdani Base",
        formula=r"$\alpha_j = \min(\mu_{A_j}, \mu_{B_j}, \mu_{D_j})$",
        subtitle="Monotonic min-AND / max-agg",
        palette="slate", shadow=False, rad=0.3, lw=0.9,
    )

    canvas.card(
        38.4, 7.2, 14.2, 5.8,
        title="Centroid Defuzzification",
        formula=r"$y^* \in [0, 1]$ (rescaled)",
        subtitle="2001-pt grid (< 1 ms)",
        palette="slate", shadow=False, rad=0.3, lw=0.9,
    )

    # Stage 2 internal vertical arrows
    canvas.arrow(45.5, 23.6, 45.5, 21.2, col=slate_c, lw=1.0, **ah)
    canvas.arrow(45.5, 15.4, 45.5, 13.0, col=slate_c, lw=1.0, **ah)

    # Bus: Stage 1 (C, U_draft, R) -> Stage 2 Fuzzification
    merge_x = 34.5
    canvas.ax.plot([30.5, merge_x], [28.3, 28.3], color=steel_c, lw=1.0, zorder=4)
    canvas.ax.plot([30.5, merge_x], [18.7, 18.7], color=steel_c, lw=1.0, zorder=4)
    canvas.ax.plot([30.5, merge_x], [8.2, 8.2], color=steel_c, lw=1.0, zorder=4)
    canvas.ax.plot([merge_x, merge_x], [8.2, 28.3], color=steel_c, lw=1.0, zorder=4)
    canvas.arrow(merge_x, 26.4, 38.4, 26.4, col=steel_c, lw=1.0, **ah)
    draw_label_pill(canvas, 34.5, 30.2, r"$(C,\,U_{\mathrm{draft}},\,R)$", fc="#FFFFFF", ec="#CBD5E1", tc=steel_c, fs=6.4)

    # =========================================================================
    # DECISION GATE 1: y* < tau_direct? (cx=60.0, cy=19.2)
    # =========================================================================
    d1_x, d1_y = 60.0, 19.2
    draw_diamond(canvas, d1_x, d1_y, 4.1, 3.6, r"$y^* < \tau_{\mathrm{direct}}$?", fs=7.2)

    # Arrow: Centroid -> Decision Gate 1
    canvas.poly_arrow([(52.6, 10.1), (55.0, 10.1), (55.0, 19.2), (d1_x - 4.1, 19.2)], col=ink, lw=1.0, **ah)
    draw_label_pill(canvas, 55.0, 14.6, r"$y^*$", fc="#FFFFFF", tc=slate_c, fs=7.0)

    # =========================================================================
    # STAGE 3A: Fast Path — System 1 (Top-Right: x: 66.8 .. 98.2, y: 21.4 .. 35.8)
    # =========================================================================
    canvas.stage_container(
        66.8, 21.4, 31.4, 14.4,
        title="3a. Fast Path — System 1 (Direct & Escalation)",
        palette="sage", ls="--", lw=1.05, rad=0.55,
    )

    canvas.card(
        68.3, 24.4, 12.6, 7.6,
        title="Reuse 32-tok Draft",
        formula="KV-cache prefix",
        subtitle="Continue /no_think\n(safe cap: 480 tok)",
        palette="sage", shadow=False, rad=0.3, lw=0.9,
    )

    canvas.card(
        82.8, 28.0, 13.8, 4.6,
        title="Post-S1 Fuzzy-OR",
        formula=r"$U_{\mathrm{post}} = \max(U_{\mathrm{draft}}, U_{\mathrm{ans}})$",
        palette="sage", shadow=False, rad=0.3, lw=0.9,
    )

    # Decision Gate 2 inside 3a: Escalate? (cx=89.7, cy=24.3)
    d2_x, d2_y = 89.7, 24.3
    draw_diamond(
        canvas, d2_x, d2_y, 4.6, 2.25,
        "Escalate?\n" + r"$y^*_{\mathrm{post}} \geq \tau_{\mathrm{esc}}$",
        fs=6.2,
    )

    # Internal arrows 3a
    canvas.poly_arrow([(80.9, 30.3), (82.8, 30.3)], col=sage_c, lw=1.0, **ah)
    canvas.arrow(89.7, 28.0, 89.7, 26.55, col=sage_c, lw=1.0, **ah)

    # Arrow: Decision 1 (Yes) -> Fast Path
    canvas.poly_arrow([(d1_x, d1_y + 3.6), (d1_x, 28.2), (68.3, 28.2)], col=sage_c, lw=1.05, **ah)
    draw_label_pill(canvas, 63.4, 29.4, "Yes (Fast)", fc="#EFF7F2", ec=sage_c, tc=sage_c, fs=6.7)

    # =========================================================================
    # STAGE 3B: Slow Path — System 2 (Bottom-Right: x: 66.8 .. 98.2, y: 2.5 .. 16.8)
    # =========================================================================
    canvas.stage_container(
        66.8, 2.5, 31.4, 14.3,
        title=None,
        palette="amber", ls="--", lw=1.05, rad=0.55,
    )
    # Right-of-entry title so the escalation arrow at x=70.5 never crosses the title
    canvas.ax.text(
        85.0, 15.35, "3b. Slow Path — System 2 (Adaptive Thinking)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color="#7C3319", zorder=5,
    )

    canvas.card(
        68.3, 4.8, 13.0, 7.8,
        title="Adaptive Budget (B)",
        formula=r"$B \in [600,\,8192]$",
        subtitle="Risk-scaled continuous\nbudget from FIS",
        palette="amber", shadow=False, rad=0.3, lw=0.9,
    )

    canvas.card(
        83.3, 4.8, 13.3, 7.8,
        title="Qwen3 Thinking",
        formula="enable_thinking=True",
        subtitle="Stop at </think> or\nbudget forcing at B",
        palette="amber", shadow=False, rad=0.3, lw=0.9,
    )

    # Internal arrow 3b
    canvas.arrow(81.3, 8.7, 83.3, 8.7, col=amber_c, lw=1.0, **ah)

    # Arrow: Decision 1 (No) -> Slow Path
    canvas.poly_arrow([(d1_x, d1_y - 3.6), (d1_x, 8.7), (68.3, 8.7)], col=amber_c, lw=1.05, **ah)
    draw_label_pill(canvas, 63.4, 9.9, "No (Think)", fc="#FDF5F0", ec=amber_c, tc=amber_c, fs=6.7)

    # Arrow: Escalation (Decision 2 Yes) -> Adaptive Budget (enters cleanly at x=70.5, left of 3b title!)
    canvas.poly_arrow(
        [(d2_x, d2_y - 2.25), (d2_x, 19.2), (70.5, 19.2), (70.5, 12.6)],
        ls="--", col=amber_c, lw=1.05, **ah,
    )
    draw_label_pill(canvas, 80.5, 19.2, "Yes (Escalate / cap / missing \\boxed)", fc="#FFFDF5", ec=amber_c, tc=amber_c, fs=6.2)

    # =========================================================================
    # OUTPUT TERMINAL (Far Right)
    # =========================================================================
    draw_terminal(canvas, 101.0, 16.6, 8.3, 5.2, "Final Answer", r"$\hat{a}$ + trace", palette="neutral")

    # Arrows: 3a (No escalate) & 3b -> Final Answer
    out_bus_x = 99.6
    canvas.poly_arrow([(d2_x + 4.6, d2_y), (out_bus_x, d2_y), (out_bus_x, 20.1), (101.0, 20.1)], col=sage_c, lw=1.05, **ah)
    draw_label_pill(canvas, 96.4, 25.4, "No", fc="#EFF7F2", ec=sage_c, tc=sage_c, fs=6.5)

    canvas.poly_arrow([(96.6, 8.7), (out_bus_x, 8.7), (out_bus_x, 18.2), (101.0, 18.2)], col=amber_c, lw=1.05, **ah)

    # =========================================================================
    # CLEAN HORIZONTAL ELSEVIER LEGEND (Bottom under Stage 2)
    # =========================================================================
    canvas.rbox(35.2, 0.7, 25.0, 2.7, fc="#FAFAFA", ec="#CBD5E1", lw=0.7, rad=0.35, z=2)
    canvas.ax.plot([36.2, 38.2], [2.05, 2.05], color=sage_c, lw=1.2, zorder=5)
    canvas.ax.text(38.6, 2.05, "Fast path", ha="left", va="center", fontsize=6.5, color="#222222", zorder=5)

    canvas.ax.plot([44.0, 46.0], [2.05, 2.05], color=amber_c, lw=1.2, zorder=5)
    canvas.ax.text(46.4, 2.05, "Slow path", ha="left", va="center", fontsize=6.5, color="#222222", zorder=5)

    canvas.ax.plot([52.2, 54.2], [2.05, 2.05], color=amber_c, lw=1.2, ls="--", zorder=5)
    canvas.ax.text(54.6, 2.05, "Escalation", ha="left", va="center", fontsize=6.5, color="#222222", zorder=5)

    out_dir = Path("/home/alfi/FuzzyThink/report/figs")
    canvas.save(out_dir, "fig0_architecture", formats=("png", "svg"), dpi=300)
    print(f"Saved {out_dir / 'fig0_architecture.png'} and .svg")


if __name__ == "__main__":
    main()
