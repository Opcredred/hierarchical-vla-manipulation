#!/usr/bin/env python3
"""
scripts/plot_publication_figures.py
Generates publication-quality figures for docs/paper.tex directly from
raw evaluation results and training logs.
"""

import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def find_roots():
    candidates_res = [
        Path(r"G:\My Drive\VLA-project\results"),
        Path(r"d:\VLA-\results"),
        Path(__file__).resolve().parent.parent / "results"
    ]
    candidates_runs = [
        Path(r"G:\My Drive\VLA-project\runs"),
        Path(r"d:\VLA-\runs"),
        Path(__file__).resolve().parent.parent / "runs"
    ]
    res_dir = next((c for c in candidates_res if c.exists()), None)
    runs_dir = next((c for c in candidates_runs if c.exists()), None)
    if not res_dir or not runs_dir:
        raise FileNotFoundError("Could not locate results and/or runs directories.")
    return res_dir, runs_dir


def main():
    res_dir, runs_dir = find_roots()
    docs_dir = Path("docs")
    docs_dir.mkdir(exist_ok=True)
    
    plt.rcParams.update({
        'font.size': 11,
        'figure.autolayout': True,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14
    })
    
    # =========================================================================
    # FIGURE 1: RLBench PerAct-18 Performance Profile (3-Seed Mean +- SD)
    # =========================================================================
    rlbench_h_seeds = [
        json.loads((res_dir / f"rlbench/hierarchical_r4_s{s}/summary.json").read_text(encoding="utf-8"))
        for s in [0, 1, 2]
    ]
    rlbench_f_seeds = [
        json.loads((res_dir / f"rlbench/flat_r4_s{s}/summary.json").read_text(encoding="utf-8"))
        for s in [0, 1, 2]
    ]
    rlbench_o = json.loads((res_dir / "rlbench/expert_replay/summary.json").read_text(encoding="utf-8"))
    
    tasks = sorted(rlbench_h_seeds[0]["per_task"].keys())
    labels = [t.replace('_', ' ').title() for t in tasks]
    h_means = [float(np.mean([d["per_task"][t]["success"] * 100 for d in rlbench_h_seeds])) for t in tasks]
    h_stds = [float(np.std([d["per_task"][t]["success"] * 100 for d in rlbench_h_seeds], ddof=1)) for t in tasks]
    f_means = [float(np.mean([d["per_task"][t]["success"] * 100 for d in rlbench_f_seeds])) for t in tasks]
    f_stds = [float(np.std([d["per_task"][t]["success"] * 100 for d in rlbench_f_seeds], ddof=1)) for t in tasks]
    o_vals = [rlbench_o["per_task"].get(t, {}).get("success", 0) * 100 for t in tasks]
    
    x = np.arange(len(tasks))
    width = 0.28
    
    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)
    ax.bar(x - width, o_vals, width, label='Expert Keyframe Oracle (88.22%)', color='#9E9E9E', alpha=0.7)
    ax.bar(x, f_means, width, yerr=f_stds, capsize=3, label='Flat Baseline (3-Seed Mean: 13.48% ± 1.27%)', color='#E53935', alpha=0.85)
    ax.bar(x + width, h_means, width, yerr=h_stds, capsize=3, label='Hierarchical Ours (3-Seed Mean: 17.33% ± 1.24%)', color='#1E88E5', alpha=0.95)
    
    ax.set_ylabel('Success Rate (%)')
    ax.set_title('RLBench PerAct-18 Evaluation Benchmark: Per-Task Success Rates (3-Seed Mean ± SD, Recipe r4 vs Expert Oracle)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.set_ylim(0, 105)
    
    fig.savefig(docs_dir / "fig1_rlbench_performance.png", bbox_inches='tight')
    plt.close(fig)
    print("[+] Saved Figure 1: docs/fig1_rlbench_performance.png")
    
    # =========================================================================
    # FIGURE 2: CALVIN Protocol P2 Multi-Subgoal Chaining (Two-Panel: ABC & D)
    # =========================================================================
    def get_calvin_rates(split_name, arm):
        p = res_dir / "calvin" / split_name / arm / "summary.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        return [x * 100 for x in d["success_at"]]
    
    abc_h = get_calvin_rates("ABC", "P2_hierarchical_s0")
    abc_f = get_calvin_rates("ABC", "P2_flat_s0")
    abc_r = get_calvin_rates("ABC", "P2_rt1_s0")
    
    d_h = get_calvin_rates("D", "P2_hierarchical_s0")
    d_h_cal = get_calvin_rates("D", "P2_hierarchical_calibrated_done_s0")
    d_h_nomem = get_calvin_rates("D", "P2_hierarchical_no_memory_s0")
    d_f = get_calvin_rates("D", "P2_flat_s0")
    d_r = get_calvin_rates("D", "P2_rt1_s0")
    
    subgoals = [1, 2, 3, 4, 5]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    
    # Panel 1: Split ABC
    ax1.plot(subgoals, abc_h, 'o-', linewidth=2.5, markersize=8, label='Hierarchical (Default Gate, 0.789)', color='#1E88E5')
    ax1.plot(subgoals, abc_f, 's--', linewidth=2.0, markersize=7, label='Flat Baseline (0.117)', color='#E53935')
    ax1.plot(subgoals, abc_r, '^:', linewidth=2.0, markersize=7, label='RT-1 Baseline (0.127)', color='#FB8C00')
    ax1.set_xlabel('Completed Subgoals in Chain (>= N)')
    ax1.set_ylabel('Success Rate (%)')
    ax1.set_title('(a) Split ABC -> D Chaining')
    ax1.set_xticks(subgoals)
    ax1.set_xticklabels(['>= 1', '>= 2', '>= 3', '>= 4', '5 / 5'])
    ax1.legend(loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.annotate('24.1x Lead\n(19.3% vs 0.8%)', xy=(2, abc_h[1]), xytext=(2.2, 28),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
                 fontsize=10, fontweight='bold', color='#0D47A1')
    
    # Panel 2: Split D
    ax2.plot(subgoals, d_h_cal, 'D-', linewidth=2.5, markersize=8, label='Hierarchical (Calibrated Gate, 1.572)', color='#0D47A1')
    ax2.plot(subgoals, d_h, 'o-', linewidth=2.2, markersize=7, label='Hierarchical (Default Gate, 1.148)', color='#1E88E5')
    ax2.plot(subgoals, d_h_nomem, 'v-.', linewidth=2.0, markersize=7, label='Hierarchical (-Memory Ablation, 0.745)', color='#8E24AA')
    ax2.plot(subgoals, d_f, 's--', linewidth=2.0, markersize=7, label='Flat Baseline (0.125)', color='#E53935')
    ax2.plot(subgoals, d_r, '^:', linewidth=2.0, markersize=7, label='RT-1 Baseline (0.101)', color='#FB8C00')
    ax2.set_xlabel('Completed Subgoals in Chain (>= N)')
    ax2.set_ylabel('Success Rate (%)')
    ax2.set_title('(b) Split D -> D Chaining & Ablations')
    ax2.set_xticks(subgoals)
    ax2.set_xticklabels(['>= 1', '>= 2', '>= 3', '>= 4', '5 / 5'])
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.annotate('68.7x Lead (Calibrated)\n(41.2% vs 0.6%)', xy=(2, d_h_cal[1]), xytext=(2.2, 48),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
                 fontsize=10, fontweight='bold', color='#0D47A1')
    
    fig.suptitle('CALVIN Protocol P2: Multi-Subgoal Chaining Under Compound Instructions', fontsize=14)
    fig.savefig(docs_dir / "fig2_calvin_p2_chaining.png", bbox_inches='tight')
    plt.close(fig)
    print("[+] Saved Figure 2: docs/fig2_calvin_p2_chaining.png")
    
    # =========================================================================
    # FIGURE 3: ALFRED Offline Policy Action Accuracy Curves
    # =========================================================================
    def get_val_curve(arm_name):
        p = runs_dir / "alfred" / arm_name / "metrics.jsonl"
        steps, accs = [], []
        for l in open(p, encoding="utf-8", errors="ignore"):
            if l.strip():
                d = json.loads(l)
                if d.get("split") == "val":
                    steps.append(d["step"] / 1000.0)
                    accs.append(d["action_acc"] * 100.0)
        return steps, accs
    
    s_ex, a_ex = get_val_curve("executor_s0")
    s_fg, a_fg = get_val_curve("flat_g_s0")
    s_fs, a_fs = get_val_curve("flat_s_s0")
    
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    ax.plot(s_ex, a_ex, 'o-', linewidth=2.5, markersize=6, label='Subgoal Executor (PDDL Subgoals)', color='#1E88E5')
    ax.plot(s_fg, a_fg, 's--', linewidth=2.0, markersize=5, label='Flat Goal Baseline (Task Desc g)', color='#E53935')
    ax.plot(s_fs, a_fs, 'd-.', linewidth=2.0, markersize=5, label='Flat Step Baseline (Goal + Steps s)', color='#43A047')
    
    ax.set_xlabel('Training Steps (x 1,000)')
    ax.set_ylabel('Held-Out Action Accuracy (%)')
    ax.set_title('ALFRED Offline Policy Learning Curves Across 40,000 Training Steps')
    ax.set_ylim(71.5, 88.5)
    ax.legend(loc='lower right', framealpha=0.95)
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Annotate final executor margin (inside upper plot area)
    if s_ex and a_ex and s_fg and a_fg:
        ax.annotate(f'+{a_ex[-1] - a_fg[-1]:.2f} pp Advantage\n({a_ex[-1]:.2f}% vs {a_fg[-1]:.2f}%)',
                    xy=(s_ex[-1], a_ex[-1]), xytext=(s_ex[-1] - 18, 86.3),
                    arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
                    fontsize=10, fontweight='bold', color='#0D47A1')
    
    # Annotate plateau at step 40k (inside clean gap between curves)
    if s_fs and a_fs:
        ax.annotate(f'Flat Plateau at 40k:\n{a_fs[-1]:.2f}% (s) vs {a_fg[-1]:.2f}% (g)',
                    xy=(s_fs[-1], a_fs[-1]), xytext=(s_fs[-1] - 18.5, 80.8),
                    arrowprops=dict(facecolor='#2E7D32', shrink=0.05, width=1, headwidth=6),
                    fontsize=10, fontweight='bold', color='#1B5E20')
        
    fig.savefig(docs_dir / "fig3_alfred_parity_curves.png", bbox_inches='tight')
    plt.close(fig)
    print("[+] Saved Figure 3: docs/fig3_alfred_parity_curves.png")


if __name__ == '__main__':
    main()
