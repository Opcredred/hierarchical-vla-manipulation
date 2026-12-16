# Reproducibility Guide: Hierarchical VLA Research

This guide provides end-to-end instructions for independently reproducing all metrics, figures, and evaluations presented in the manuscript *"Enhancing Long-Horizon Reasoning and Planning in Vision-Language-Action Models via Hierarchical Planner-Executor Architecture"*.

---

## 1. Quickstart: 15-Second Local CPU Paper Audit
You do **not** need a GPU, CoppeliaSim, PyBullet, or Unity installed to verify every single paper number from raw experimental rollouts. The repository includes an exhaustive audit suite that re-derives all metrics on CPU in ~15 seconds:

```bash
# Clone or navigate to the repository
cd d:/VLA-

# Run the master audit suite
python scripts/audit/run_all_audits.py
```

### What this verifies:
1. `scripts/audit/rederive_rlbench.py`: Recomputes the 900 RLBench PerAct-18 Recipe r4 evaluation episodes, Wilson 95% score intervals, and Fisher exact test p-values.
2. `scripts/audit/rederive_calvin.py`: Recomputes the 16,000 multi-step chains across CALVIN Split ABC and Split D, the Wilcoxon signed-rank statistics ($p = 1.4 \times 10^{-91}$), and the 1,000-sample bootstrap confidence intervals.
3. `scripts/audit/rederive_alfred.py`: Recomputes all 3,282 ALFRED closed-loop rollouts across Valid Seen (820 episodes) and Valid Unseen (821 episodes), verifying denominators, goal-condition metrics, and mean steps.
4. `scripts/audit/audit_runtime_cost.py`: Re-derives Colab runtime session logs, compute unit billing, and credit conservation records.
5. `scripts/audit/rederive_paper_numbers.py`: Exhaustively cross-references every numerical claim in `docs/paper.tex` and `docs/paper_tables.tex` against raw ground truth data.

---

## 2. Generating Publication Figures and Tables

### Render 300 DPI Figures
To re-render Figures 1, 2, and 3 from raw evaluation summaries:
```bash
python scripts/plot_publication_figures.py
```
Outputs:
- `docs/fig1_rlbench_performance.png` (RLBench PerAct-18 task comparison)
- `docs/fig2_calvin_p2_chaining.png` (CALVIN multi-step chaining survival curves)
- `docs/fig3_alfred_parity_curves.png` (ALFRED training action accuracy curves terminating honestly at step 31k)

### Generate Standalone LaTeX Tables
To dynamically regenerate LaTeX Tables 1–5 from raw evaluation summaries:
```bash
python scripts/generate_paper_tables.py
```
Output:
- `docs/paper_tables.tex`

---

## 3. Compiling the LaTeX Manuscript

### Using the Pre-Packaged Submission Archive:
A self-contained archive is pre-compiled at:
`docs/vla_hierarchical_paper_bundle.zip` (670 KB)

1. Upload `vla_hierarchical_paper_bundle.zip` to [Overleaf](https://www.overleaf.com) via **New Project $\rightarrow$ Upload Project**.
2. Set compiler to `pdfLaTeX` and click **Recompile**.

### Local LaTeX Compilation:
If TeX Live is installed:
```bash
cd docs
pdflatex paper.tex
pdflatex paper.tex
```

---

## 4. Full Closed-Loop Simulation Setup (Colab GPU)

To re-run closed-loop evaluations in the simulators (requires NVIDIA GPU with $\ge 16$ GB VRAM):

### Environment Setup
```bash
# In Google Colab or Linux environment:
bash colab/setup.sh calvin rlbench alfred
```

### Benchmark Evaluation Commands
1. **RLBench PerAct-18**:
   ```bash
   python -m hvla.eval.rlbench_eval --recipe r4 --episodes-per-task 25 --device cuda
   ```
2. **CALVIN (Split ABC / D)**:
   ```bash
   python -m hvla.eval.calvin_eval --split val --chains 1000 --protocol p2 --device cuda
   ```
3. **ALFRED (AI2-THOR 2.1.0)**:
   ```bash
   python -m hvla.eval.alfred_eval --split valid_seen --model-type hierarchical --device cuda
   ```

---

## 5. Repository Checkpoint & Result Mapping
All authoritative raw evaluation summaries and episode JSONL logs are archived in Google Drive under:
`G:\My Drive\VLA-project\` (or `Google Drive/VLA-project/`)

- CALVIN raw evaluation logs: `results/calvin/`
- RLBench raw evaluation logs: `results/rlbench/`
- ALFRED episode JSONL logs: `results/alfred/valid_seen/` and `results/alfred/valid_unseen/`
