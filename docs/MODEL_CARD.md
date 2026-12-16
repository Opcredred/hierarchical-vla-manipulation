# Model Card: Hierarchical Planner-Executor Vision-Language-Action Architecture (H-VLA)

## Model Details
- **Architecture Name**: Hierarchical Planner–Executor VLA (H-VLA)
- **Model Type**: Modular Two-Tier Vision-Language-Action Architecture for Long-Horizon Robotic Manipulation
- **Components**:
  - **High-Level Multimodal Semantic Planner ($\pi_{\text{plan}}$)**: Fine-tuned Flan-T5-base (~248M parameters) augmented with $N_{\text{vis}} = 17$ projected visual prefix embeddings from a frozen DINOv2 ViT-S/14 backbone and an explicit completed-subgoal memory buffer $\mathcal{M}_t$. Autoregressively emits structured subgoal plans delimited by `[PLAN]` and `[END]` tokens.
  - **Low-Level Closed-Loop Visuomotor Executor ($\pi_{\text{exec}}$)**: DINOv2 ViT-S/14 visual encoder (first 8 transformer blocks frozen), frozen MiniLM-L6-v2 text encoder, and a 4-layer bidirectional multimodal fusion transformer ($d_{\text{model}}=384$, 6 heads). Outputs continuous/keyframe/discrete actions, $16\times 16$ spatial interaction affordance masks (ALFRED), and a learned binary subtask termination probability $p_t^{\text{done}} \in [0, 1]$ governed by a calibrated temporal gate ($\tau_{\text{done}}$, patience $P_{\text{done}}$, minimum execution guard $t_{\min}$).
- **Author**: Dhruvin Bhandari (Sole Author · Independent Researcher, Ahmedabad, Gujarat, India · ORCID: [0009-0001-6706-5795](https://orcid.org/0009-0001-6706-5795))
- **Repository**: https://github.com/Opcredred/hierarchical-vla-manipulation
- **Date**: December 2026
- **License**: Apache-2.0 (source code, audit scripts, and rollout evaluation logs). Underlying simulation benchmarks remain subject to their respective licenses (CALVIN: MIT; RLBench: Non-commercial/Academic; ALFRED: MIT).

---

## Intended Use & Scope Boundaries
### Intended Applications
- Controlled empirical and diagnostic analysis of hierarchical planner–executor factorization versus capacity-matched monolithic baselines under constrained single-GPU compute.
- Multi-stage simulated tabletop manipulation (RLBench PerAct-18, CALVIN Splits ABC$\to$D and D$\to$D) and household mobile manipulation (ALFRED / AI2-THOR 2.1.0).

### Out-of-Scope & Limitations
- **Simulation-Only Validation**: All 31,014 evaluated rollouts were executed in CoppeliaSim/PyRep, PyBullet, and AI2-THOR 2.1.0. Real-world hardware transfer and safety-critical deployment are out of scope without physical calibration and safety verification.
- **Controlled Compute Ceiling**: Models are trained strictly on annotated demonstration splits on a single NVIDIA L4 GPU without large-scale unannotated play pretraining (e.g., 2.4M play frames used by HULC/MDT/GR-1). Absolute benchmark scores therefore sit below large-scale play-pretrained SOTA, isolating architectural factorization rather than pursuing raw leaderboard peaks.
- **Physical Affordance Bottleneck (ALFRED)**: Over 84% of closed-loop AI2-THOR episode terminations stem from `max_fails` (10 simulator interaction failures due to 2D-to-3D mask unprojection and collision bounds) rather than high-level planning failures.

---

## Audited Empirical Summary (31,014 Total Rollouts; 28,564 Closed-Loop Policy Rollouts)

All metrics below are independently recomputed from raw JSONL rollout logs in `results/` via `python scripts/audit/run_all_audits.py`:

| Benchmark | Protocol / Track | Hierarchical (Ours) | Matched Flat Baseline | Key Statistical / Diagnostic Context |
| :--- | :--- | :--- | :--- | :--- |
| **RLBench PerAct-18** | 3-Seed Recipe `r4` ($N=1,350$/arm) | **17.33% ± 1.24%** (234/1,350) | 13.48% ± 1.27% (182/1,350) | $+3.85 \pm 1.86$ pp (+28.59% rel.); pooled $z=2.77, p=0.0056$; paired $t=3.58$, one-sided $p=0.035$ |
| **CALVIN Split ABC** | P2 Compound ($N=1,000$, $s_0$) | **0.789 ± 0.070*** | 0.117 ± 0.022* (RT-1: 0.127) | $6.74\times$ mean lead; $24.1\times$ at $\ge 2$ (19.3% vs 0.8%, $p \ll 10^{-15}$) |
| **CALVIN Split D** | P2 Calibrated Gate ($N=1,000$, $s_0$) | **1.572 ± 0.093*** (Default: 1.148) | 0.125 ± 0.021* (RT-1: 0.101) | $12.58\times$ mean lead; $68.7\times$ at $\ge 2$ (41.2% vs 0.6%); 70 full 5/5 chains |
| **CALVIN Split D** | P1 Calibrated Gate ($N=1,000$, $s_0$) | **1.502 ± 0.092*** (Default: 1.070) | 0.598 (Oracle Exec: 1.920) | Gate calibration (+40.4%) closes 50.8% of gap to oracle-subgoal ceiling |
| **CALVIN Split D** | `-Memory` Ablation ($N=200$, P2) | **0.745 ± 0.068*** | Full Planner: 1.050 | Offline exact plan drops 100% $\to$ 58.79%; $\ge 2$ chaining collapses 27.4% $\to$ 2.0% |
| **ALFRED Valid Seen** | `g` / `s` ($N=820$ each) | **6.31%** (`g`) / **6.59%** (`s`) GC-SR | 6.07% (`g`) / 6.54% (`s`) GC-SR | `s`: 0.49% SR (4/820 each); Hierarchical solves 3 four-stage clean-and-place vs 0 for Flat Step |
| **ALFRED Valid Unseen** | `g` / `s` ($N=821$ each) | **6.42%** (`g`) / **7.08%** (`s`) GC-SR | 6.37% (`g`) / 6.84% (`s`) GC-SR | 0.00% binary SR; `g` triples horizon ($3.55\times$); `s` reaches 75.03% init exact plan |
| **ALFRED Offline (40k)** | 18,774 Val Frames | **85.65%** Action Acc (Exec) | 78.20% (`g`) / 78.34% (`s`) | Step Parity: Flat gains +0.15 pp from `s` text; Planner gains +18.56 pp exact plan (89.65% vs 71.09%) |

*\*CALVIN $\pm$ values denote single-seed ($s_0$) bootstrap 95% confidence interval half-widths, not cross-seed standard deviations.*

---

## Compute & Environmental Footprint
- **Hardware**: Single NVIDIA L4 GPU (24 GB VRAM, ~72 W TDP) on Google Colab Pro.
- **Total Audited Compute**: ~40–45 GPU hours ($\approx 3.1\text{ kWh}$, $\approx 1.3\text{ kg CO}_2\text{e}$).
