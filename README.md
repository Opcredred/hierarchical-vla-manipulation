# Hierarchical Planner–Executor Vision–Language–Action (H-VLA) Architecture

Code, training configurations, audited rollout evaluation dataset (**31,014 evaluated episodes**; **28,564 closed-loop policy rollouts**), live closed-loop simulator demonstrations, and manuscript artifacts for:

> **"Long-Horizon Robotic Manipulation via Hierarchical Planner–Executor Factorization: A Controlled Multi-Benchmark Evaluation of Vision–Language–Action Architectures"**  
> **Author:** Dhruvin Bhandari (ORCID: [0009-0001-6706-5795](https://orcid.org/0009-0001-6706-5795)) · Independent Researcher, Ahmedabad, Gujarat, India  
*Prepared for submission to* **Autonomous Intelligent Systems** *(Springer Nature, e-ISSN 2730-616X)*

![H-VLA Working Prototype Across Three Physics Simulators](docs/presentation_media/tri_benchmark_working_showcase.png)

---

## Live Closed-Loop Rollouts (3 Physics Simulators)

All animations below are recorded directly from closed-loop policy rollouts in **PyBullet (CALVIN)**, **CoppeliaSim 4.1 (RLBench)**, and **AI2-THOR 2.1.0 (ALFRED)**.

### 1. CALVIN (PyBullet) — 5-Step Continuous 7-DoF Long-Horizon Chaining

| H-VLA vs. Matched Flat Baseline (Protocol P2, Chain #86) | Full 5/5 Chain Execution & Explicit Memory Trace |
| :---: | :---: |
| ![CALVIN H-VLA vs Flat Comparison](docs/presentation_media/calvin_hvla_vs_flat_comparison.gif) | ![CALVIN H-VLA 5/5 Chain](docs/presentation_media/calvin_hvla_5of5_chain.gif) |
| *H-VLA solves all **5/5** sequential subgoals under compound instructions while the matched flat baseline stalls at **0/5**.* | *Tier 1 Planner updates completed-step memory $M_t$ as the calibrated termination gate verifies each subgoal.* |

<details>
<summary>View CALVIN 5/5 Keyframe Filmstrip</summary>

![CALVIN 5/5 Keyframe Strip](docs/presentation_media/calvin_5of5_keyframe_strip.png)

</details>

### 2. RLBench (CoppeliaSim 4.1) — 3D Tabletop Keyframe Manipulation

| `close_jar` (Recipe `r4`, Ep 4) | `turn_tap` (Recipe `r4`, Ep 0) |
| :---: | :---: |
| ![RLBench H-VLA Close Jar](docs/presentation_media/rlbench_hvla_close_jar.gif) | ![RLBench H-VLA Turn Tap](docs/presentation_media/rlbench_hvla_turn_tap.gif) |
| *H-VLA 3-seed mean: **25.3% ± 8.3%** vs. Flat **6.7% ± 6.1%** (multi-stage lid pickup & jar placement).* | *H-VLA 3-seed mean: **80.0% ± 8.0%** vs. Flat **50.7% ± 10.1%** (+29.3 pp multi-stage lead).* |

<details>
<summary>View RLBench Keyframe Filmstrips (<code>close_jar</code> & <code>turn_tap</code>)</summary>

![RLBench Close Jar Keyframe Strip](docs/presentation_media/rlbench_hvla_close_jar_keyframe_strip.png)
![RLBench Turn Tap Keyframe Strip](docs/presentation_media/rlbench_hvla_turn_tap_keyframe_strip.png)

</details>

### 3. ALFRED (AI2-THOR 2.1.0) — 3D Household Multi-Stage Clean-and-Place

![ALFRED H-VLA 4-Stage Clean and Place](docs/presentation_media/alfred_hvla_4stage_clean_and_place.gif)

*Trial `T20190908_140701_251653`: **"Get wash rag wet and put it away in drawer."** H-VLA completes all 6 PDDL subgoals (**100% goal solved, SPL = 0.767, 0 API fails**) with Tier 2 predicted 16×16 spatial affordance masks.*

<details>
<summary>View ALFRED 6-Subgoal Keyframe Filmstrip</summary>

![ALFRED 4-Stage Keyframe Strip](docs/presentation_media/alfred_4stage_keyframe_strip.png)

</details>

---

## Architecture Overview

<p align="center">
  <img src="docs/presentation_media/architecture_simple.png" alt="H-VLA High-Level Architecture" width="75%" />
</p>

<details>
<summary>View Full Technical System Architecture & Publication Figures (Fig. 1–4)</summary>

![System Architecture](docs/ais_submission/fig1_architecture.png)
![RLBench Performance](docs/ais_submission/fig2_rlbench_performance.png)
![CALVIN P2 Chaining](docs/ais_submission/fig3_calvin_p2_chaining.png)
![ALFRED Parity Curves](docs/ais_submission/fig4_alfred_parity_curves.png)

</details>

---

## 25-Second Local CPU Verification (Zero GPU / Zero Simulator Required)

Every numerical claim, confidence interval, statistical test, and table entry in the manuscript can be independently re-derived from the raw JSONL rollout logs included in `results/` and `runs/`:

```bash
pip install -r requirements.txt
python scripts/audit/run_all_audits.py
```

This executes five independent forensic audits across:
- **RLBench PerAct-18** (`results/rlbench/`): 3-seed Recipe `r4` ($N = 1,350$ episodes/architecture), recipe progressions `r1`–`r3`, and expert keyframe replay (5,850 episodes total).
- **CALVIN Splits ABC$\to$D & D$\to$D** (`results/calvin/`): 16,600 closed-loop chains across Protocols P1 and P2, termination-gate calibration, and 3 planner component ablations (`-Memory`, `-Vision`, `-Plan Tokens`).
- **ALFRED Seen & Unseen (`g` & `s`)** (`results/alfred/`, `runs/alfred/`): 6,564 closed-loop AI2-THOR rollouts across all 8 arms + 40,000-step offline validation logs.

To regenerate the publication figures (`docs/ais_submission/fig1–fig4`):
```bash
python scripts/plot_architecture_figure.py
python scripts/plot_publication_figures.py
```

---

## Headline Empirical Results (Audited Ground Truth)

| Benchmark | Protocol / Evaluation Scope | Hierarchical (Ours) | Matched Flat Baseline | Key Finding |
| :--- | :--- | :--- | :--- | :--- |
| **RLBench PerAct-18** | 3-Seed Recipe `r4` ($N=1,350$/arm) | **17.33% ± 1.24%** (234/1,350) | 13.48% ± 1.27% (182/1,350) | **+3.85 ± 1.86 pp (+28.59% rel.)**; pooled $z=2.77, p=0.0056$; positive on all 3 seeds |
| **CALVIN Split ABC$\to$D** | P2 Compound Instructions ($N=1,000$, $s_0$) | **0.789 ± 0.070*** | 0.117 ± 0.022* (RT-1: 0.127) | **$6.74\times$ mean lead**; **$24.1\times$ at $\ge 2$** (19.3% vs 0.8%, $p \ll 10^{-15}$) |
| **CALVIN Split D$\to$D** | P2 Calibrated Gate ($N=1,000$, $s_0$) | **1.572 ± 0.093*** (Default: 1.148) | 0.125 ± 0.021* (RT-1: 0.101) | **$12.58\times$ mean lead**; **$68.7\times$ at $\ge 2$**; **70 full 5/5 chains** |
| **CALVIN Split D$\to$D** | P1 Calibrated Gate ($N=1,000$, $s_0$) | **1.502 ± 0.092*** (Default: 1.070) | 0.598 (Oracle Exec: 1.920) | Gate calibration (+40.4%) closes **50.8%** of the gap to oracle-subgoal ceiling |
| **CALVIN Split D$\to$D** | `-Memory` Ablation ($N=200$, P2) | **0.745 ± 0.068*** | Full Planner: 1.050 | Offline exact plan drops $100\% \to 58.79\%$; $\ge 2$ chaining collapses $27.4\% \to 2.0\%$ |
| **ALFRED Valid Seen** | Goal (`g`) & Step (`s`), $N=820$/arm | **6.31%** (`g`) / **6.59%** (`s`) GC-SR | 6.07% (`g`) / 6.54% (`s`) GC-SR | `s`: solves **3 four-stage clean-and-place** episodes (2.68% SR) vs 0 for Flat Step |
| **ALFRED Valid Unseen** | Goal (`g`) & Step (`s`), $N=821$/arm | **6.42%** (`g`) / **7.08%** (`s`) GC-SR | 6.37% (`g`) / 6.84% (`s`) GC-SR | `g`: triples horizon ($3.55\times$); `s`: highest unseen GC-SR & 75.03% init exact plan |
| **ALFRED Offline (40k)** | 18,774 Held-Out Frames | **85.65%** Action Acc (Exec) | 78.20% (`g`) / 78.34% (`s`) | **Step Parity**: Flat gains +0.15 pp from `s` text; Planner gains **+18.56 pp** exact plan |

*\*CALVIN $\pm$ values report single-seed ($s_0$) bootstrap 95% confidence interval half-widths.*

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `docs/ais_submission/` | Complete *Autonomous Intelligent Systems* (Springer Nature `sn-jnl`) submission package: `ais_manuscript.tex`, `sn-bibliography.bib`, `sn-jnl.cls`, `sn-mathphys-num.bst`, 300-DPI figures (`fig1–fig4`), `COVER_LETTER.md`, `TITLE_PAGE.md`, `SUGGESTED_REVIEWERS.md`, and `SUBMISSION_CHECKLIST.md` |
| `docs/presentation_media/` | Closed-loop rollout GIFs, keyframe filmstrips, simulator dashboards, tri-benchmark showcase banner, and high-level architecture diagram across RLBench, CALVIN, and ALFRED |
| `hvla/` | Core Python package: multimodal planner (`Flan-T5-base` + DINOv2 prefix), visuomotor executors (CALVIN, RLBench, ALFRED), RT-1 baseline, closed-loop evaluators, and resumable orchestrator |
| `scripts/audit/` | Independent CPU-only forensic audit scripts (`run_all_audits.py`, `rederive_rlbench.py`, `rederive_calvin.py`, `rederive_alfred.py`, `rederive_paper_numbers.py`) |
| `scripts/` | Figure generation (`plot_architecture_figure.py`, `plot_publication_figures.py`), dynamic LaTeX table generation (`generate_paper_tables.py`), and environment setup scripts |
| `colab/` | Single-GPU Google Colab L4 environment build and training/evaluation runners |
| `results/` | Complete ground-truth raw closed-loop rollout JSONL records and summaries across RLBench, CALVIN, and ALFRED (~35 MB) |
| `runs/` | Training hyperparameter configurations (`config.json`) and step-by-step training/validation curves (`metrics.jsonl`) across all trained models (~2 MB; large `.pt` checkpoints excluded from git) |
| `docs/MODEL_CARD.md` | Model specifications, scope boundaries, compute profile, and environmental footprint |
| `docs/REPRODUCIBILITY.md` | End-to-end CPU audit and GPU reproduction instructions |
| `docs/AUDIT_REPORT.md` | Internal forensic audit record documenting verification and remediation of all experimental pipelines |

---

## License & Citation

Source code, audit scripts, and rollout evaluation logs are released under the **Apache License 2.0** (`LICENSE`). Underlying robotics benchmarks remain subject to their original licenses (RLBench: academic/non-commercial; CALVIN: MIT; ALFRED: MIT). See `CITATION.cff` for citation metadata.
