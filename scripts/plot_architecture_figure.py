#!/usr/bin/env python3
"""
scripts/plot_architecture_figure.py
Generates a clean, publication-grade 300-DPI vector (PDF) and raster (PNG)
system architecture schematic for the Hierarchical Planner-Executor VLA paper
formatted for Springer Nature's Autonomous Intelligent Systems.
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#FFFFFF", ec="#1E4E79",
             lw=1.35, title_size=8.6, sub_size=7.1, title_color="#0F2942", bold=True):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold" if bold else "normal",
                color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_size, color="#334155", linespacing=1.25, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold" if bold else "normal",
                color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#1E293B", lw=1.45, ls="-"):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arrow)


def main():
    out_dir = Path(__file__).resolve().parent.parent / "docs" / "ais_submission"
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
    })

    fig, ax = plt.subplots(figsize=(12.2, 6.8), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer Tier 1 container (top: y=0.60..0.97)
    tier1 = FancyBboxPatch(
        (0.035, 0.60), 0.925, 0.365,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#F1F6FC", edgecolor="#1565C0", linewidth=1.6, zorder=1
    )
    ax.add_patch(tier1)
    ax.text(0.05, 0.945,
            "Tier 1: High-Level Multimodal Semantic Planner  ($\\pi_{\\mathrm{plan}}$)  —  Triggered at Subgoal Boundaries",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#0D47A1", zorder=2)

    # Outer Tier 2 container (bottom: y=0.03..0.44)
    tier2 = FancyBboxPatch(
        (0.035, 0.035), 0.925, 0.405,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor="#F3FAF5", edgecolor="#2E7D32", linewidth=1.6, zorder=1
    )
    ax.add_patch(tier2)
    ax.text(0.05, 0.422,
            "Tier 2: Low-Level Closed-Loop Visuomotor Executor  ($\\pi_{\\mathrm{exec}}$)  —  Operates at Every Control Step $t$",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#1B5E20", zorder=2)

    # --- Tier 1 Boxes (clean 3-column layout, zero crossing arrows!) ---
    # Left stack: Instruction, Visual Prefix, Memory Buffer
    draw_box(ax, 0.055, 0.835, 0.255, 0.082,
             "Compound Instruction ($\\mathcal{I}$)",
             "Multi-stage natural language goal", fc="#FFFFFF", ec="#1976D2")
    draw_box(ax, 0.055, 0.728, 0.255, 0.082,
             "Frozen DINOv2 ViT-S/14",
             "Linear proj. $\\rightarrow N_{\\mathrm{vis}}=17$ tokens $\\mathbf{v}_{\\mathrm{scene}}$", fc="#FFFFFF", ec="#1976D2")
    draw_box(ax, 0.055, 0.620, 0.255, 0.082,
             "Completed-Subgoal Memory ($\\mathcal{M}_t$)",
             "Explicit state register $[s_1, \\dots, s_{k-1}]$", fc="#FFF8E1", ec="#E65100", title_color="#BF360C")

    # Center: Flan-T5-base
    draw_box(ax, 0.395, 0.665, 0.235, 0.21,
             "Flan-T5-base\nEncoder–Decoder",
             "248M params; visual prefix\n+ instruction $\\mathcal{I}$ + memory $\\mathcal{M}_t$",
             fc="#E3F2FD", ec="#0D47A1", title_size=9.5, sub_size=7.4)

    # Right: Structured Plan Output
    draw_box(ax, 0.705, 0.675, 0.235, 0.19,
             "Structured Plan Output",
             "[PLAN] $s_k$ [PLAN] $s_{k+1}$ $\\dots$ [END]\nExtract active subgoal $s_k$",
             fc="#FFFFFF", ec="#0D47A1", title_size=9.0, sub_size=7.3)

    # Tier 1 Arrows (clean parallel entry into Flan-T5!)
    draw_arrow(ax, 0.318, 0.876, 0.388, 0.825, color="#0D47A1")
    draw_arrow(ax, 0.318, 0.769, 0.388, 0.769, color="#0D47A1")
    draw_arrow(ax, 0.318, 0.661, 0.388, 0.715, color="#E65100", lw=1.6)
    draw_arrow(ax, 0.638, 0.770, 0.697, 0.770, color="#0D47A1")

    # --- Tier 2 Boxes ---
    # Left stack: Visual Encoder, Subgoal Text Encoder
    draw_box(ax, 0.055, 0.250, 0.235, 0.132,
             "Visual Encoder",
             "DINOv2 ViT-S/14 (8 blocks frozen)\nRGB / Depth / XYZ $\\rightarrow \\mathbf{E}_{\\mathrm{vis}}$",
             fc="#FFFFFF", ec="#2E7D32")
    draw_box(ax, 0.055, 0.068, 0.235, 0.132,
             "Subgoal Text Encoder",
             "Frozen MiniLM-L6-v2\nActive subgoal $s_k \\rightarrow \\mathbf{E}_{\\mathrm{lang}}$",
             fc="#FFFFFF", ec="#2E7D32")

    # Center-left: Fusion Trunk
    draw_box(ax, 0.335, 0.135, 0.195, 0.195,
             "4-Layer Bidirectional\nFusion Transformer",
             "$d_{\\mathrm{model}}=384$, 6 heads\n+ Proprioception tokens",
             fc="#E8F5E9", ec="#1B5E20", title_size=8.8, sub_size=7.3)

    # Center-right: Three output heads
    draw_box(ax, 0.575, 0.295, 0.175, 0.095,
             "Action Primitive Head",
             "7-DoF / 3D keyframe / discrete", fc="#FFFFFF", ec="#1B5E20", title_size=8.1, sub_size=6.8)
    draw_box(ax, 0.575, 0.180, 0.175, 0.090,
             "Interaction Mask Head",
             "$16\\times 16$ affordance (ALFRED)", fc="#FFFFFF", ec="#1B5E20", title_size=8.1, sub_size=6.8)
    draw_box(ax, 0.575, 0.060, 0.175, 0.092,
             "Termination Head",
             "Subtask done prob. $p_t^{\\mathrm{done}}$", fc="#FFF3E0", ec="#E65100", title_color="#BF360C", title_size=8.1, sub_size=6.8)

    # Right: Simulated Environment & Calibrated Gate
    draw_box(ax, 0.785, 0.245, 0.158, 0.145,
             "Simulated Env.",
             "RLBench / CALVIN / ALFRED\nNext frame $\\mathcal{O}_{t+1}$",
             fc="#ECEFF1", ec="#37474F", title_color="#263238", title_size=8.4, sub_size=6.9)
    draw_box(ax, 0.785, 0.060, 0.158, 0.145,
             "Calibrated Gate",
             "$p_t^{\\mathrm{done}} > \\tau_{\\mathrm{done}}$ for $P_{\\mathrm{done}}$ steps\nGuard $t \\geq t_{\\min}$",
             fc="#FFF8E1", ec="#E65100", title_color="#BF360C", title_size=8.4, sub_size=6.9)

    # Tier 2 Arrows
    draw_arrow(ax, 0.298, 0.316, 0.328, 0.270, color="#1B5E20")
    draw_arrow(ax, 0.298, 0.134, 0.328, 0.195, color="#1B5E20")
    draw_arrow(ax, 0.538, 0.280, 0.568, 0.340, color="#1B5E20")
    draw_arrow(ax, 0.538, 0.232, 0.568, 0.225, color="#1B5E20")
    draw_arrow(ax, 0.538, 0.185, 0.568, 0.108, color="#BF360C")
    draw_arrow(ax, 0.758, 0.342, 0.778, 0.342, color="#263238")
    draw_arrow(ax, 0.758, 0.225, 0.778, 0.285, color="#263238")
    draw_arrow(ax, 0.758, 0.106, 0.778, 0.125, color="#BF360C")

    # --- Inter-Tier Communication Channel (y=0.45..0.59, 3 cleanly separated horizontal buses!) ---
    # Bus 1 (y=0.555): Orange dashed feedback from Calibrated Gate -> Memory Buffer M_t
    ax.plot([0.951, 0.982, 0.982, 0.182, 0.182], [0.132, 0.132, 0.560, 0.560, 0.612],
            color="#E65100", linewidth=1.65, linestyle="--", zorder=5)
    draw_arrow(ax, 0.182, 0.585, 0.182, 0.614, color="#E65100", lw=1.65)
    ax.text(0.57, 0.560, "Subtask Complete / Timeout  $\\rightarrow$  Append $s_k$ to $\\mathcal{M}_t$ & Trigger Closed-Loop Replan",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#BF360C",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFF3E0", ec="#E65100", lw=0.9), zorder=6)

    # Bus 2 (y=0.510): Blue solid Active Subgoal s_k from Structured Plan Output -> Subgoal Text Encoder (routed cleanly down left channel x=0.025)
    ax.plot([0.822, 0.822, 0.312, 0.312, 0.172, 0.172], [0.667, 0.512, 0.512, 0.225, 0.225, 0.207],
            color="#0D47A1", linewidth=1.65, zorder=5)
    draw_arrow(ax, 0.172, 0.224, 0.172, 0.204, color="#0D47A1", lw=1.65)
    ax.text(0.57, 0.512, "Active Subgoal Directive  $s_k$  (Isolated from Distal Instruction Clauses)",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0D47A1",
            bbox=dict(boxstyle="round,pad=0.22", fc="#E3F2FD", ec="#1565C0", lw=0.9), zorder=6)

    # Bus 3 (y=0.468): Dark-gray dotted Closed-Loop Observation O_t from Env -> Visual Encoders (routed along x=0.015)
    ax.plot([0.864, 0.864, 0.014, 0.014, 0.047], [0.398, 0.468, 0.468, 0.316, 0.316],
            color="#455A64", linewidth=1.3, linestyle=":", zorder=4)
    ax.plot([0.014, 0.014, 0.047], [0.316, 0.769, 0.769],
            color="#455A64", linewidth=1.3, linestyle=":", zorder=4)
    draw_arrow(ax, 0.032, 0.316, 0.049, 0.316, color="#455A64", lw=1.3)
    draw_arrow(ax, 0.032, 0.769, 0.049, 0.769, color="#455A64", lw=1.3)
    ax.text(0.57, 0.468, "Closed-Loop Visual Observation  $\\mathcal{O}_t$  (Shared Across Planner & Executor)",
            ha="center", va="center", fontsize=7.6, color="#37474F",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#90A4AE", lw=0.8), zorder=6)

    fig.savefig(out_dir / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_architecture.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Regenerated clean {out_dir / 'fig1_architecture.pdf'} and .png")


if __name__ == "__main__":
    main()
