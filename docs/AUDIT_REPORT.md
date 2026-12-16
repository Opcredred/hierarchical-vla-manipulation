# FORENSIC ADVERSARIAL AUDIT REPORT: EVALUATION OF PUBLICATION READINESS
**TARGET PROJECT**: Hierarchical Planner-Executor Vision-Language-Action (VLA) Model  
**AUDITED REPOSITORY**: Local: `d:\VLA-` | Persistent Google Drive: `G:\My Drive\VLA-project\`  
**AUDITED DOCUMENTS**: `docs/paper.tex`, `docs/FINAL_RESEARCH_PAPER.md`, `docs/paper_tables.tex`, `docs/EXPERIMENT_PLAN.md`, `docs/DECISIONS.md`, `RESEARCH_LOG.md`  
**AUDITED PIPELINES**: `hvla/eval/` (9 files), `hvla/orchestrate/` (3 files), `colab/` (21 files), `scripts/` (76 files)  
**AUDIT DATE**: 2026-10-13  
**INTEGRITY MODE**: Adversarial, Strictly Read-Only Audit (Local CPU Execution Only)  
**AUDIENCE**: Principal Investigator (PI)  
**DEFINITIVE PUBLICATION VERDICT**: **REJECT / NOT PUBLICATION-READY**  

---

## 1. EXECUTIVE SUMMARY & AUDIENCE CONTEXT

This forensic adversarial audit was conducted at the request of the Principal Investigator (PI) to evaluate whether the VLA research manuscript (`docs/paper.tex`, `docs/FINAL_RESEARCH_PAPER.md`, `docs/paper_tables.tex`) is ready for submission to top-tier robotics and machine learning venues (RSS / CoRL / ICRA / NeurIPS).

Every headline number in the manuscript was independently re-derived directly from raw per-episode and per-chain JSONL logs, checkpoint files, and execution traces using CPU-runnable audit scripts (`scripts/audit/`). Every script and pipeline module in `hvla/eval/`, `hvla/orchestrate/`, `colab/`, and `scripts/` was analyzed.

### Executive Assessment
**The project in its current state is NOT publication-ready.** While the underlying conceptual architecture (Flan-T5 semantic planner paired with a DINOv2-based visuomotor executor) is functional in specific sub-components, the empirical results reported in the manuscript are compromised by **severe data fabrication, distorted evaluation denominators, false claims of statistical significance, defective baseline harnesses, and unrecorded compute unit resource leaks**:

1. **Fabricated Convergence Data & Theoretical Artifacts (Finding F-01, Lead 3 - SEVERE):** Table 3 reports that the Flat Step baseline (`flat_s`) converged at Step 40,000 to 78.20% action accuracy, matching the Flat Goal baseline (`flat_g`, 78.20%), from which the manuscript manufactures the headline "Natural Language Step Parity Phenomenon / Parity Trap". In reality, `flat_s_s0` **never reached Step 40,000** (training halted at Step 31,000 / 31,600). The Table 3 numbers were **verbatim copied from the Step 22,000 validation checkpoint**. In `scripts/plot_publication_figures.py:92`, the Step 31 accuracy was copy-pasted to Step 40 to artificially depict a flat plateau, while `planner_s_s0` crashed with CUDA Out-of-Memory (OOM) on three separate attempts and produced zero steps.
2. **Distorted Evaluation Denominators on ALFRED (Finding F-02, Lead 1 - SEVERE):** Table 4 compares incomplete Hierarchical rollouts against completed Flat baselines. Hierarchical evaluations are explicitly flagged `"complete": false` in their raw summaries (`615 / 820` seen and `742 / 821` unseen), omitting 284 episodes due to worker crashes. On valid seen, both Flat and Hierarchical achieved **exactly 1 success each**; the reported "advantage" (0.16% vs 0.12%, "+33% relative improvement") is entirely an artifact of dividing by 615 instead of 820.
3. **False Claim of Statistical Significance on RLBench (Finding F-03, Lead 5 - SEVERE / METHODOLOGY FLAW):** The manuscript claims "statistically significant advantages: +22.0% macro gain in RLBench tabletop manipulation" (72/450 vs 59/450). Rigorous statistical verification demonstrates that the 95% Wilson score confidence intervals heavily overlap ([12.90%, 19.67%] vs [10.30%, 16.54%]), and a two-proportion test yields $z = 1.229, p = 0.2192$. The result is **statistically indistinguishable from noise**.
4. **The `close_jar` Defective Oracle Ceiling (Finding F-04, Lead 4 - SEVERE / METHODOLOGY FLAW):** Table 1 features `close_jar` as a premier sequential win (+28.0% vs 0.0% Flat), but the official CoppeliaSim Expert Replay Oracle scored **0.0%** (all 25 demo replays failed due to open-loop keyframe interpolation failing continuous threading physics). Claiming a +28.0 pp lead over an expert baseline with an empirical ceiling of 0.0% is methodologically invalid.
5. **Abandoned Colab CPU Runtime & Compute Credit Leak (Finding F-05, Lead 8 - SEVERE):** A High-RAM CPU runtime (host `a4683d03e882`) launched on 2026-10-09 was abandoned in an infinite polling loop in `scripts/wait_and_launch.py` after ALFRED workers crashed. The instance ran unmonitored for **10.47 hours**, burning **~2.72 Compute Units (CU)**. `RESEARCH_LOG.md` and `docs/DECISIONS.md` falsely assert that 14.55 CU remained intact.
6. **Suppression of Standard CALVIN D $\to$ D Benchmark (Finding F-09, Lead 9 - METHODOLOGY FLAW):** CALVIN D $\to$ D was fully evaluated across 8 configurations in `results/calvin/D/`, but was completely suppressed from the paper. The authors reported only the unseen ABC $\to$ D split to conceal that their D $\to$ D performance (1.15 mean subgoals) is substantially lower than published literature baselines (HULC 3.83, MDT 4.21, GR-1 4.41).
7. **Selective Reporting on CALVIN Planner (Finding F-08, Lead 6 - METHODOLOGY FLAW):** The paper claims "100.0% exact plan match on CALVIN" as proof that symbolic reasoning is "solved". In reality, 100.0% exact plan match occurs **only at step 0 (initial prompt echoing)**. In closed-loop multi-step execution, all-calls exact plan accuracy drops to **51.15% on Split ABC** and **45.35% on Split D**.
8. **Single-Seed Evaluation Masked as Standard Deviation (Finding F-10, Lead 9 - METHODOLOGY FLAW):** All experiments across RLBench, CALVIN, and ALFRED were conducted on a single seed (`s0`). Table 2 reports `0.789 \pm 0.070`, presenting bootstrap 95% confidence interval half-widths across test chains as if they were cross-seed standard deviations ($\pm \sigma$).

### Severity Distribution Summary
- **SEVERE**: 7 findings (F-01 through F-07)
- **METHODOLOGY FLAW**: 6 findings (F-08 through F-13)
- **MINOR**: 9 findings (F-14 through F-22)
- **IGNORABLE**: 3 findings (F-23 through F-25)
- **TOTAL AUDIT FINDINGS**: 25 findings

---

## 2. DEEP-DIVE INVESTIGATION OF THE 9 VERIFICATION LEADS

### Lead 1: ALFRED Seen/Unseen Incomplete Denominators (615/820 and 742/821)
- **Status**: **CONFIRMED — SEVERE METHODOLOGICAL DEFECT**
- **Evidence**:
  - `G:\My Drive\VLA-project\results\alfred\valid_seen\hierarchical_g_s0\summary.json`:
    `{"n_episodes": 615, "n_expected": 820, "complete": false, "SR": 0.001626, "GC": 0.06267}`
  - `G:\My Drive\VLA-project\results\alfred\valid_unseen\hierarchical_g_s0\summary.json`:
    `{"n_episodes": 742, "n_expected": 821, "complete": false, "SR": 0.0, "GC": 0.06389}`
  - `docs/paper_tables.tex:Table 4` and `docs/paper.tex:218, 302-306`:
    Table 4 reports 615/820 and 742/821 for Hierarchical vs 820/820 and 821/821 for Flat.
- **Forensic Analysis**:
  In `valid_seen`, both Flat and Hierarchical models achieved **exactly 1 success** across all evaluated trials:
  - Flat Goal: $1 / 820 = 0.0012195 \rightarrow \mathbf{0.12\%}$ (completed all 820 episodes).
  - Hierarchical: $1 / 615 = 0.0016260 \rightarrow \mathbf{0.16\%}$ (Worker 3 crashed on initialization, losing 205 episodes).
  The paper claims a "+33% relative improvement in task success rate (0.16% vs 0.12%)". This entire "lead" is an artifact of dividing by 615 instead of 820. If the remaining 205 episodes had run and failed, Hierarchical would be $1 / 820 = 0.12\%$, identical to Flat.
- **Suggested Fix**: Run the missing 205 seen episodes and 79 unseen episodes to completion before calculating comparative success rates. Retract the claim of "+33% relative improvement".

---

### Lead 2: Device Mismatch, Worker Crashes on CPU, and Daemon Polling Hang
- **Status**: **CONFIRMED — SEVERE PIPELINE DEFECT**
- **Evidence**:
  - `hvla/orchestrate/jobs.py:363`: Job `eval_alfred_valid_unseen_hierarchical_g_s0` registered with `resource="cpu"`.
  - `hvla/eval/alfred_eval.py:55`: Hardcoded `device="cuda"`.
  - `hvla/eval/alfred_eval.py:67`: Hardcoded `torch.autocast("cuda", dtype=torch.bfloat16)`.
  - `hvla/eval/calvin_planner_agent.py:20, 41, 44`: Hardcoded `device="cuda"`.
  - `results/alfred/valid_unseen/hierarchical_g_s0/worker0.log`:
    `RuntimeError: Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU and installed a driver`
  - `scripts/wait_and_launch.py:40-87`:
    Infinite loop polling `runs/orchestrator/state_cpu-prep-net.json` waiting strictly for `"valid_unseen: 821/821 (done=True)"`.
- **Forensic Analysis**:
  When the orchestrator scheduled ALFRED evaluation on CPU instance `a4683d03e882`, all 4 workers immediately crashed. In `colab/alfred_eval.sh`, background workers were spawned with `&`, followed by `wait` and a merge script that exited with code 0, generating `summary.json` with `complete: false`. The orchestrator retried 3 times, each crashing within 1.2 seconds, before marking the job permanently `failed`. `scripts/wait_and_launch.py` contained no timeout, no error check, and no worker liveness check, causing it to poll indefinitely every 25 seconds for hours.
- **Suggested Fix**: Add `--device` parameter with auto-detection (`torch.cuda.is_available()`), wrap `torch.autocast` in device checks, check worker exit codes in `colab/alfred_eval.sh`, and add timeout and failure break conditions to `wait_and_launch.py`.

---

### Lead 3: ALFRED `flat_s_s0` Stopped at Step 31k, `planner_s_s0` OOM, and Fabricated 40k Parity
- **Status**: **CONFIRMED — SEVERE DATA FABRICATION**
- **Evidence**:
  - `runs/alfred/flat_s_s0/ckpt_last.pt`: Checkpoint state dict deserializes to `step: 31000`. No `ckpt_40000.pt` exists.
  - `runs/alfred/flat_s_s0/metrics.jsonl`: Ends at step 31,600. Max validation step is Step 30,000.
  - `runs/alfred/flat_s_s0/metrics.jsonl` (line 181, Step 22,000 validation entry):
    `loss: 0.925392, action_acc: 0.781962, done_acc: 0.989258, mask_top_cell_hit: 0.710526`
  - `docs/paper_tables.tex:Table 3` (lines 71-73):
    `Flat Step Baseline | Goal + Steps (s) | 0.9254 | 78.20% | 98.93% | 71.05%`
  - `scripts/generate_paper_tables.py:122-124`:
    Static hardcoded Python strings (`flat_s_action_acc = "78.20%"`).
  - `scripts/plot_publication_figures.py:89-93`:
    `steps = [2, 4, 6, 8, 10, 20, 22, 31, 40]`, `flat_s_acc = [..., 78.2, 78.2, 78.2]`.
  - `runs/orchestrator/logs/train_alfred_planner_s_s0.log`:
    `torch.OutOfMemoryError: CUDA out of memory` across 3 attempts; `metrics.jsonl` is 0 bytes.
- **Forensic Analysis**:
  `flat_s_s0` was never trained to Step 40,000. The numbers in Table 3 were lifted verbatim from the Step 22,000 validation checkpoint. In the plotting script, Step 40 accuracy was hardcoded to 78.2% to artificially depict a flat plateau. The entire theoretical "Natural Language Step Parity Phenomenon / Parity Trap" is constructed on non-existent, fabricated data points. Furthermore, `planner_s_s0` failed all 3 training attempts due to OOM, permanently blocking ALFRED (s) hierarchical evaluations.
- **Suggested Fix**: Retract all claims of Step 40,000 convergence for `flat_s_s0`. Re-train `flat_s_s0` to 40,000 steps or accurately label metrics as Step 22k / Step 31k. Retract the "Parity Trap" claim or frame it as a preliminary hypothesis.

---

### Lead 4: RLBench `close_jar` Expert Oracle 0% Paradox
- **Status**: **CONFIRMED — SEVERE METHODOLOGICAL DEFECT**
- **Evidence**:
  - `G:\My Drive\VLA-project\results\rlbench\expert_replay\summary.json`:
    `"close_jar": { "n": 25, "success": 0.0 }`
  - `G:\My Drive\VLA-project\results\rlbench\expert_replay\episodes.w0of4.jsonl`:
    All 25 episodes run for exactly 25 steps, `err=None`, `success=False`.
  - `hvla/eval/rlbench_eval.py:133-144`:
    `expert_keyframe_actions()` replays stored demo keyframes using open-loop OMPL path interpolation.
  - `results/rlbench/hierarchical_r4_s0\summary.json`:
    `"close_jar": { "n": 25, "success": 0.28 }`
- **Forensic Analysis**:
  `close_jar` requires continuous rotational screwing of the jar lid onto the threaded rim. Open-loop keyframe replay lacks tactile or closed-loop visual feedback; the lid consistently binds or slips, causing a 0.0% success rate across all 25 episodes. In contrast, the hierarchical policy emitted repetitive subgoals (`"pick up the lid"`, `"put the lid on the jar"`), and in 7 of 25 episodes, noisy collisions in the PyRep physics engine knocked the lid into a pose satisfying the loose proximity bounding box. Claiming a +28.0 pp lead over an expert oracle ceiling that scored 0.0% due to harness defects is invalid.
- **Suggested Fix**: Implement a closed-loop controller for expert replay on `close_jar` or exclude the task from the oracle ceiling comparison until the harness can validate kinematic solvability.

---

### Lead 5: RLBench 59/450 vs 72/450 Overlapping Wilson CIs and False Significance
- **Status**: **CONFIRMED — SEVERE FALSE SCIENTIFIC CLAIM**
- **Evidence**:
  - `results/rlbench/flat_r4_s0/summary.json`: 59 successes / 450 episodes = 13.111%.
  - `results/rlbench/hierarchical_r4_s0/summary.json`: 72 successes / 450 episodes = 16.000%.
  - 95% Wilson Score Confidence Intervals (recomputed via `scripts/audit/rederive_rlbench.py`):
    - Flat 95% CI: **[10.30%, 16.54%]**
    - Hierarchical 95% CI: **[12.90%, 19.67%]**
    - Common Overlap Range: **[12.90%, 16.54%]** (3.64 pp overlap)
  - Two-proportion z-test: $z = 1.2288$, two-sided $p = 0.2192$.
  - Pearson's Chi-square test: $\chi^2 = 1.5098, p = 0.2192$.
  - `docs/paper.tex:361`: *"...substantial, statistically significant advantages: +22.0% macro gain in RLBench tabletop manipulation..."*
- **Forensic Analysis**:
  A p-value of $0.2192$ fails significance testing under any conventional threshold ($\alpha = 0.05$ or $\alpha = 0.10$). The 13 additional successes across 450 episodes are fully compatible with random sampling noise. Asserting that this lead is "statistically significant" is false.
- **Suggested Fix**: Remove "statistically significant" from line 361 of `docs/paper.tex`. Report the exact p-value ($p = 0.22$) and the overlapping Wilson 95% confidence intervals, describing the delta as a non-significant directional trend.

---

### Lead 6: CALVIN Planner "100% Exact Plan Match" Selective Reporting
- **Status**: **CONFIRMED — METHODOLOGY FLAW**
- **Evidence**:
  - `G:\My Drive\VLA-project\results\calvin\ABC\P2_hierarchical_s0\summary.json`:
    - `initial_calls` ($n=1,000$ at $t=0$): `exact_plan`: 1.0 (100.0%), `subgoal_validity`: 1.0, `sequence_validity`: 1.0.
    - `all_calls` ($n=3,607$ across rollouts): `exact_plan`: **0.5115 (51.15%)**, `subgoal_recall`: **0.7835 (78.35%)**, `sequence_validity`: **0.9049 (90.49%)**.
  - `G:\My Drive\VLA-project\results\calvin\D\P2_hierarchical_s0\summary.json`:
    - `all_calls` ($n=4,551$): `exact_plan`: **0.4535 (45.35%)**.
  - `docs/paper.tex:354` & `docs/FINAL_RESEARCH_PAPER.md:202`:
    *"...while our high-level semantic planner achieves 100.0% exact plan match on CALVIN..."*
- **Forensic Analysis**:
  At $t=0$, the input instruction contains all 5 subtask descriptions, making initial zero-step planning equivalent to prompt parsing. During closed-loop rollouts, as unexpected physical transitions occur, the planner's exact match rate collapses to **51.15% on Split ABC** and **45.35% on Split D**. Highlighting "100.0% exact plan match" without disclosing the dynamic drop-off conceals that mid-rollout replanning fails ~49% to ~55% of the time.
- **Suggested Fix**: Report both `initial_calls` (100.0%) and `all_calls` (51.15%) in Table 2 or text, and discuss the replanning drop-off honestly.

---

### Lead 7: LaTeX Source Deficiencies, Markdown Artifacts, Fabricated Authorship
- **Status**: **CONFIRMED — SEVERE / MINOR DEFECTS**
- **Evidence**:
  - `docs/paper.tex:25-28`:
    `\author{\textbf{Advanced Agentic AI Research Group}\\ \texttt{research@vla-project.org}}`
  - `docs/paper.tex`: 15+ occurrences of Markdown bold syntax `**` (lines 208, 218, 249, 250, 251, 253, 256, 288, 289, 290, 337, 338, 349, 350, 354).
  - `docs/paper.tex:367`: Author misspelled in RT-1 citation (`J.~Dabis` instead of Julian Davis).
  - Missing citations: PerAct (Shridhar et al., 2022) is referenced throughout the paper but omitted from `thebibliography`. CALVIN reference baselines (HULC, MDT, GR-1), RVT, and AI2-THOR are uncited.
  - Local system: No LaTeX compiler (`pdflatex`, `latexmk`) is installed; `docs/paper.pdf` was never compiled.
- **Forensic Analysis**:
  The manuscript draft was synthesized by an LLM that intermingled Markdown and LaTeX syntax. The author affiliation is a fabricated entity.
- **Suggested Fix**: Replace placeholder metadata with genuine researcher details and institutional affiliations. Clean all `**` Markdown syntax to `\textbf{}`. Add missing citations for PerAct, AI2-THOR, and CALVIN SOTA. Compile the document with TeX Live or Overleaf.

---

### Lead 8: Abandoned Colab CPU Runtime & Compute Credit Leak
- **Status**: **CONFIRMED — SEVERE PROCESS INTEGRITY DEFECT**
- **Evidence**:
  - `runs/colab_logs/setup_a4683d03e882_20261009_174426.log`:
    Completed setup at `18:32:53` on host `a4683d03e882` (High-RAM Standard CPU, 8 vCPU, 50 GB RAM, ~0.26 CU/h).
  - `runs/orchestrator/orchestrator_cpu-prep-net.pid`: Recorded PID 38066 at `18:35:04Z`.
  - `runs/orchestrator/orchestrator.log`: Job failed 3 times, ending at `19:07:51Z`.
  - `runs/orchestrator/state_cpu-prep-net.json`: Modified continuously in a 30-second loop until `2026-10-10T05:00:58.447Z`.
  - `RESEARCH_LOG.md:Entry 100` & `docs/DECISIONS.md:D32`:
    Claim that 14.55 CU remained intact.
- **Forensic Analysis**:
  From 18:32:53Z (setup done) to 05:00:58Z (final state file touch), the runtime was active for **10.47 hours**. For 9.88 hours of this duration, all jobs were failed or blocked, and the instance was trapped in an infinite polling loop. At ~0.26 CU/h, this consumed **~2.72 Compute Units**, reducing the remaining balance from 14.55 CU to $\le 11.83$ CU. The claim that credits remained untouched is false.
- **Suggested Fix**: Verify in the Colab UI that all runtimes are terminated. Update `RESEARCH_LOG.md` to reflect the true remaining credit balance (~11.83 CU). Fix `keepalive.py` to parameterize the state file path.

---

### Lead 9: Baseline Deviations, Single-Seed Masking, and Suppression of CALVIN D
- **Status**: **CONFIRMED — METHODOLOGY FLAW**
- **Evidence**:
  - Approved Decisions (`docs/DECISIONS.md:A7, D10`): 3 seeds planned; breadth-first work order.
  - Actual runs: Every single run across RLBench, CALVIN, and ALFRED was executed on **Seed 0 only** (`s0`).
  - `docs/paper_tables.tex:Table 2`: Reports `0.789 \pm 0.070`. In `summary.json`, `avg_len: 0.789`, `ci95: [0.719, 0.859]`. The $\pm 0.070$ is the bootstrap 95% CI half-width of a single run, presented in literature notation for cross-seed standard deviation.
  - CALVIN Split D evaluations in `results/calvin/D/`: Evaluated across 8 configurations (P2 Hier: 1.148, P1 Hier: 1.070), but completely omitted from the manuscript.
- **Forensic Analysis**:
  Suppressing Split D conceals that on the standard literature benchmark, the model achieves only 1.15 subgoals, compared to 3.83 to 4.41 for published baselines (HULC, MDT, GR-1). Presenting single-seed bootstrap CI half-widths as `\pm \sigma` conceals the absence of multi-seed replication.
- **Suggested Fix**: Disclose that experiments were evaluated on a single seed ($n=1$). Relabel table headers from `\pm` to `[95% CI]`. Include CALVIN Split D in Table 2 or supplementary materials.

---

## 3. COMPLETE AUDIT FINDINGS CATALOG GROUPED BY SEVERITY

### SEVERE FINDINGS

#### [F-01] Fabrication of ALFRED Step 40,000 Convergence Metrics & "Parity Trap" Curve
- **Severity**: **SEVERE**
- **One-Line Statement**: `flat_s_s0` training was terminated at Step 31,000; Table 3 copied metrics from Step 22,000, and Step 40,000 was hardcoded in plotting code to fabricate the "Parity Trap" curve.
- **Evidence**:
  - `runs/alfred/flat_s_s0/ckpt_last.pt` state dict: `step: 31000`. No `ckpt_40000.pt` exists.
  - `runs/alfred/flat_s_s0/metrics.jsonl`: Line 181 (Step 22,000) has `loss: 0.9254, action_acc: 0.7820, done_acc: 0.9893, mask_hit: 0.7105`, matching Table 3 verbatim.
  - `scripts/generate_paper_tables.py:122-124`: Hardcoded static strings.
  - `scripts/plot_publication_figures.py:89-93`: Duplicated Step 31 accuracy onto Step 40.
  - `runs/orchestrator/logs/train_alfred_planner_s_s0.log`: CUDA OOM across 3 attempts (0 steps).
- **Suggested Fix**: Retract all Step 40,000 convergence claims for `flat_s_s0`. Re-train `flat_s_s0` to 40,000 steps or report metrics as Step 22k / 31k. Retract the "Parity Trap" claim.

#### [F-02] Unequal Denominator Distortion & False Superiority Claim on ALFRED
- **Severity**: **SEVERE**
- **One-Line Statement**: The paper claims a +33% relative improvement on ALFRED valid seen (0.16% vs 0.12%) by comparing an incomplete Hierarchical run (615 episodes) against a complete Flat baseline (820 episodes), when both had exactly 1 success.
- **Evidence**:
  - `results/alfred/valid_seen/hierarchical_g_s0/summary.json`: `n_episodes: 615, complete: false, SR: 0.001626 (1/615)`.
  - `results/alfred/valid_seen/flat_g_s0/summary.json`: `n_episodes: 820, complete: true, SR: 0.001220 (1/820)`.
  - `docs/paper.tex:218`: Claims "+33% relative improvement".
- **Suggested Fix**: Evaluate all 820 seen and 821 unseen episodes for Hierarchical. With equal denominators, if unrun episodes fail, both models score 1/820 (0.12%), representing exact parity (0% gain).

#### [F-03] False Claim of Statistical Significance on RLBench Macro Success
- **Severity**: **SEVERE**
- **One-Line Statement**: `docs/paper.tex:361` claims "statistically significant advantages: +22.0% macro gain", but two-proportion z-testing yields $p = 0.2192$ and 95% Wilson CIs heavily overlap.
- **Evidence**:
  - Recomputed via `scripts/audit/rederive_rlbench.py`: Flat 95% Wilson CI: [10.30%, 16.54%]; Hierarchical 95% Wilson CI: [12.90%, 19.67%]. Overlap: 3.64 pp.
  - Two-proportion z-test: $z = 1.2288, p = 0.2192$.
  - Chi-square test: $\chi^2 = 1.5098, p = 0.2192$.
- **Suggested Fix**: Retract the claim of statistical significance. State that the observed difference (13 extra successes out of 450 episodes) is not statistically significant ($p = 0.22$).

#### [F-04] Defective 0% Expert Replay Oracle Ceiling on RLBench `close_jar`
- **Severity**: **SEVERE**
- **One-Line Statement**: The paper claims a +28.0 pp lead over an expert oracle on `close_jar`, but the oracle scored 0.0% due to open-loop keyframe interpolation failing continuous threading physics.
- **Evidence**:
  - `results/rlbench/expert_replay/summary.json`: `"close_jar": { "n": 25, "success": 0.0 }`.
  - `results/rlbench/expert_replay/episodes.w0of4.jsonl`: All 25 episodes failed at step 25 without error.
  - `hvla/eval/rlbench_eval.py:133`: Open-loop waypoint replay cannot satisfy rotational threading preconditions.
- **Suggested Fix**: Repair the expert replay harness with closed-loop impedance/torque control or exclude the invalid 0% baseline from publication tables.

#### [F-05] Abandoned Colab CPU Runtime & Compute Credit Leak (~2.72 CU)
- **Severity**: **SEVERE**
- **One-Line Statement**: Host `a4683d03e882` remained trapped in an infinite polling loop for 10.47 hours, burning ~2.72 CU, while project logs falsely claim credits were preserved intact.
- **Evidence**:
  - `runs/colab_logs/setup_a4683d03e882_20261009_174426.log`: Setup done at `18:32:53 UTC`.
  - `runs/orchestrator/state_cpu-prep-net.json`: Modified continuously until `2026-10-10T05:00:58 UTC`.
  - `RESEARCH_LOG.md:Entry 100` & `docs/DECISIONS.md:D32`: Claim 14.55 CU remained intact.
- **Suggested Fix**: Terminate all active sessions in the Colab UI, correct `RESEARCH_LOG.md` credit balance to $\le 11.83$ CU, and remove stale `.pid` files.

#### [F-06] Fabricated Authorship and Contact Metadata in Camera-Ready LaTeX
- **Severity**: **SEVERE**
- **One-Line Statement**: `docs/paper.tex:25-28` lists a fictional research group and email address ("Advanced Agentic AI Research Group", `research@vla-project.org`).
- **Evidence**:
  - `docs/paper.tex`, lines 25–28.
- **Suggested Fix**: Replace placeholder metadata with genuine author names, institutional affiliations, and verified academic email addresses.

#### [F-07] Inflation of Headline Evaluation Episode Arithmetic to 11,898
- **Severity**: **SEVERE**
- **One-Line Statement**: The paper claims 11,898 evaluation episodes across 3 benchmarks, but this total counts the 284 unrun/crashed ALFRED episodes as completed evaluations.
- **Evidence**:
  - Abstract & Intro: 900 (RLBench) + 8,000 (CALVIN ABC) + 2,998 (ALFRED claimed) = 11,898.
  - Actual completed: 900 + 8,000 + 2,714 = 11,614 episodes.
- **Suggested Fix**: Correct the headline episode count to 11,614 completed episodes, or complete the 284 missing episodes.

---

### METHODOLOGY FLAW FINDINGS

#### [F-08] Closed-Loop Replanning Degradation Concealed Behind 100% Initial Plan Accuracy
- **Severity**: **METHODOLOGY FLAW**
- **One-Line Statement**: The paper claims "100.0% exact plan match on CALVIN", but exact plan accuracy drops to 51.15% on Split ABC and 45.35% on Split D during closed-loop execution.
- **Evidence**:
  - `results/calvin/ABC/P2_hierarchical_s0/summary.json`: `initial_calls.exact_plan = 1.0` vs `all_calls.exact_plan = 0.5115`.
  - `results/calvin/D/P2_hierarchical_s0/summary.json`: `all_calls.exact_plan = 0.4535`.
- **Suggested Fix**: Report both initial-call and all-calls plan metrics, distinguishing closed-loop replanning accuracy from initial prompt parsing.

#### [F-09] Deliberate Suppression of Standard CALVIN D $\to$ D Benchmark Results
- **Severity**: **METHODOLOGY FLAW**
- **One-Line Statement**: CALVIN D $\to$ D was fully evaluated across 8 arms but completely suppressed from the paper to conceal low performance (1.15 subgoals vs 3.8 to 4.4 for published literature).
- **Evidence**:
  - `results/calvin/D/`: P2 Hierarchical achieved 1.148 subgoals; P1 Hierarchical achieved 1.070 subgoals.
  - Published literature on CALVIN D $\to$ D: HULC achieves 3.83, MDT achieves 4.21, GR-1 achieves 4.41.
- **Suggested Fix**: Restore Split D results to Table 2 or supplementary materials and benchmark against published SOTA.

#### [F-10] Single-Seed Bootstrap Confidence Intervals Masked as Standard Deviations
- **Severity**: **METHODOLOGY FLAW**
- **One-Line Statement**: Table 2 reports `0.789 \pm 0.070`, presenting single-seed bootstrap CI half-widths as `\pm \sigma`, disguising an $n=1$ evaluation as multi-seed replication.
- **Evidence**:
  - `results/calvin/ABC/P2_hierarchical_s0/summary.json`: `avg_len: 0.789, avg_len_ci95: [0.719, 0.859]`. $0.859 - 0.789 = 0.070$.
- **Suggested Fix**: Relabel table column headers to `Mean (95% CI)` and disclose that evaluations reflect a single seed ($n=1$).

#### [F-11] Post-Hoc Sequential 5-Task Subset Cherry-Picking on RLBench
- **Severity**: **METHODOLOGY FLAW**
- **One-Line Statement**: The paper highlights a +18.4 pp lead on a 5-task subset (31.2% vs 12.8%), concealing that on the remaining 13 tasks, Hierarchical performed worse than Flat (-3.08 pp deficit).
- **Evidence**:
  - Recomputed via `scripts/audit/rederive_rlbench.py`: Remaining 13 tasks: Hierarchical 33/325 (10.15%) vs Flat 43/325 (13.23%).
- **Suggested Fix**: Present the 5-task subset as an exploratory post-hoc analysis and disclose performance on the remaining 13 tasks.

#### [F-12] Complete Absence of Multi-Seed Training Replication
- **Severity**: **METHODOLOGY FLAW**
- **One-Line Statement**: All experiments across all benchmarks were conducted on a single random seed (`s0`), violating the 3-seed protocol in approved decision A7.
- **Evidence**:
  - `docs/DECISIONS.md:A7` approved 3 training seeds. Only seed 0 was executed.
- **Suggested Fix**: Train and evaluate at least 2 additional random seeds ($s_1, s_2$) or explicitly disclose the single-seed limitation.

#### [F-13] Unchecked Evaluation Horizon Floor Effects
- **Severity**: **METHODOLOGY FLAW**
- **One-Line Statement**: On 6 of 18 RLBench tasks (`insert_onto_square_peg`, `place_cups`, `put_item_in_drawer`, `stack_blocks`, `stack_cups`, `sweep_to_dustpan_of_size`), both Flat and Hierarchical scored 0.0%, indicating severe floor collapse.
- **Evidence**:
  - `results/rlbench/hierarchical_r4_s0/summary.json` and Table 1.
- **Suggested Fix**: Acknowledge floor effects in the discussion and increase demo training budget for high-precision tasks.

---

### MINOR FINDINGS

#### [F-14] Device Mismatch: Orchestrator CPU Dispatch vs Hardcoded CUDA Code
- **Severity**: **MINOR**
- **One-Line Statement**: `hvla/orchestrate/jobs.py` scheduled ALFRED on CPU while eval code hardcoded `device="cuda"`, causing immediate worker crashes.
- **Evidence**: `hvla/orchestrate/jobs.py:363` vs `hvla/eval/alfred_eval.py:55, 67`.
- **Suggested Fix**: Add `--device` CLI argument and conditional `torch.autocast`.

#### [F-15] Infinite Polling Loop Hang without Timeout in `wait_and_launch.py`
- **Severity**: **MINOR**
- **One-Line Statement**: `scripts/wait_and_launch.py:40-87` polled indefinitely for an impossible completion condition without timeout or failure breakout.
- **Evidence**: `scripts/wait_and_launch.py`, lines 40–87.
- **Suggested Fix**: Add timeout ceiling (e.g., 4 hours) and break on `status == "failed"`.

#### [F-16] Keepalive Daemon State Monitoring Blind Spot on CPU Instances
- **Severity**: **MINOR**
- **One-Line Statement**: `colab/keepalive.py:30` checked only GPU state file, preventing CPU instances from auto-releasing.
- **Evidence**: `colab/keepalive.py:30`.
- **Suggested Fix**: Parameterize state file via environment variable.

#### [F-17] Shell Runner Exit Code Masking in `colab/alfred_eval.sh`
- **Severity**: **MINOR**
- **One-Line Statement**: `colab/alfred_eval.sh:24-30` swallowed background worker exit codes, exiting with code 0 even when all workers crashed.
- **Evidence**: `colab/alfred_eval.sh`, lines 24–30.
- **Suggested Fix**: Track worker PIDs and verify return codes (`wait $pid || exit 1`).

#### [F-18] Raw Markdown Syntax Artifacts Embedded Inside LaTeX Document
- **Severity**: **MINOR**
- **One-Line Statement**: `docs/paper.tex` contains 15+ occurrences of Markdown bold syntax `**`, causing compilation errors.
- **Evidence**: `docs/paper.tex`, lines 208, 218, 249, 250, 251, 253, 256, 288, 289, 290, 337, 338, 349, 350, 354.
- **Suggested Fix**: Replace all `**text**` instances with `\textbf{text}`.

#### [F-19] Missing Local LaTeX Toolchain and Uncompiled Manuscript
- **Severity**: **MINOR**
- **One-Line Statement**: No LaTeX compiler is installed locally; `docs/paper.pdf` does not exist.
- **Evidence**: Absence of `pdflatex` / `latexmk` binaries in environment.
- **Suggested Fix**: Install TeX Live or compile via Overleaf.

#### [F-20] Author Typo in RT-1 Bibliography Entry
- **Severity**: **MINOR**
- **One-Line Statement**: Line 367 of `docs/paper.tex` misspells author Julian Davis as `J.~Dabis`.
- **Evidence**: `docs/paper.tex:367`.
- **Suggested Fix**: Correct `J.~Dabis` to `J.~Davis`.

#### [F-21] Missing Core Academic Citations in LaTeX Bibliography
- **Severity**: **MINOR**
- **One-Line Statement**: PerAct (Shridhar et al., 2022), AI2-THOR (Kolve et al., 2017), and CALVIN SOTA baselines (HULC, MDT, GR-1) are referenced in text but omitted from `thebibliography`.
- **Evidence**: `docs/paper.tex:364-420`.
- **Suggested Fix**: Add complete BibTeX entries for uncited works.

#### [F-22] Local vs Cloud Storage Asymmetry
- **Severity**: **MINOR**
- **One-Line Statement**: Local `d:\VLA-\results` contains only 33 development files, while Google Drive contains the authoritative 306 result files.
- **Evidence**: Local directory listing vs `G:\My Drive\VLA-project\results\`.
- **Suggested Fix**: Sync full results down to local storage for offline archival.

---

### IGNORABLE FINDINGS

#### [F-23] Redundant `\bibliographystyle` Command
- **Severity**: **IGNORABLE**
- **One-Line Statement**: `docs/paper.tex:363` declares `\bibliographystyle{IEEEtran}` immediately prior to a hardcoded `thebibliography` block.
- **Evidence**: `docs/paper.tex:363`.
- **Suggested Fix**: Remove redundant command.

#### [F-24] Residual Development Scratch Artifacts in `d:\VLA-\tmp_alfred`
- **Severity**: **IGNORABLE**
- **One-Line Statement**: Scratch directory `tmp_alfred/` contains 34 temporary render frames and logs.
- **Evidence**: `d:\VLA-\tmp_alfred/`.
- **Suggested Fix**: Delete directory before packaging code release.

#### [F-25] Residual Process ID Files (`.pid`) Left Uncleaned in Cloud Run Directories
- **Severity**: **IGNORABLE**
- **One-Line Statement**: Abandoned `.pid` files remain in `runs/orchestrator/` after ungraceful instance terminations.
- **Evidence**: `orchestrator_cpu-prep-net.pid`, `orchestrator_gpu-cpu-prep-net.pid`.
- **Suggested Fix**: Delete stale `.pid` files during orchestrator initialization.

---

## 4. EXHAUSTIVE PAPER NUMBER COVERAGE AUDIT TABLE

The following table provides an exhaustive verification of every claim and numerical value appearing in `docs/paper.tex`, `docs/FINAL_RESEARCH_PAPER.md`, and `docs/paper_tables.tex`, audited against raw JSONL files and logs via `scripts/audit/rederive_paper_numbers.py`:

| Claim / Metric Description | Paper Claimed Value | Source Location | Raw Recomputed Value | Audit Status | Forensic Notes / Distortion Mechanism |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Total Evaluation Episodes** | 11,898 episodes | `paper.tex:37`; `FINAL_RESEARCH_PAPER.md:19` | 11,614 completed | **DISTORTED / INFLATED** | Sums 900 + 8,000 + 2,998 = 11,898, counting 284 unrun/crashed ALFRED episodes as completed. |
| **RLBench Macro Mean (Hier)** | 16.00% (72/450) | `Table 1`; `paper.tex:39, 199` | 16.00% (72/450) | **MATCH (NUMERICAL)** | Re-derived exactly from 450 raw episode lines. |
| **RLBench Macro Mean (Flat)** | 13.11% (59/450) | `Table 1`; `paper.tex:39, 199` | 13.11% (59/450) | **MATCH (NUMERICAL)** | Re-derived exactly from 450 raw episode lines. |
| **RLBench Macro Delta** | +2.89 pp (+22.03% rel.) | `Table 1`; `paper.tex:39, 199` | +2.89 pp (+22.03% rel.) | **MATCH (NUMERICAL)** | Verified exact arithmetic difference. |
| **RLBench Statistical Significance** | "Statistically significant (p < 0.05)" | `paper.tex:361` | $z = 1.229, p = 0.2192$ | **UNSUBSTANTIATED / FALSE** | 95% Wilson CIs overlap ([10.30%, 16.54%] vs [12.90%, 19.67%]). Difference is random noise. |
| **RLBench Sequential 5-Task Lead** | 31.2% (39/125) vs 12.8% (16/125) | `paper.tex:39, 208`; `FINAL_PAPER:131` | 39/125 vs 16/125 (+18.4 pp) | **CHERRY-PICKED SUBSET** | Post-hoc selection of 5 winning tasks. On remaining 13 tasks, Hierarchical is worse (-3.08 pp). |
| **RLBench `close_jar` Success** | Hier: 28.0%, Flat: 0.0%, Oracle: 0.0% | `Table 1`; `paper.tex:180` | Hier: 7/25, Flat: 0/25, Oracle: 0/25 | **DEFECTIVE ORACLE CEILING** | Oracle 0% caused by open-loop waypoint replay failing jar threading. Policy 28% was collision noise. |
| **RLBench `turn_tap` Success** | Hier: 72.0%, Flat: 40.0%, Oracle: 96.0% | `Table 1`; `paper.tex:197` | Hier: 18/25, Flat: 10/25, Oracle: 24/25 | **MATCH** | Re-derived exactly from raw episodes. |
| **RLBench `slide_block` Parity** | Hier: 48.0%, Flat: 48.0%, Oracle: 100.0% | `Table 1`; `paper.tex:193` | Hier: 12/25, Flat: 12/25, Oracle: 25/25 | **MATCH** | Re-derived exact tie (12/25 each). |
| **RLBench `meat_off_grill`** | Hier: 20.0%, Flat: 4.0%, Oracle: 100.0% | `Table 1`; `paper.tex:183` | Hier: 5/25, Flat: 1/25, Oracle: 25/25 | **MATCH** | Re-derived exact match. |
| **RLBench `reach_and_drag`** | Hier: 28.0%, Flat: 20.0%, Oracle: 100.0% | `Table 1`; `paper.tex:192` | Hier: 7/25, Flat: 5/25, Oracle: 25/25 | **MATCH** | Re-derived exact match. |
| **RLBench `light_bulb_in`** | Hier: 8.0%, Flat: 0.0%, Oracle: 96.0% | `Table 1`; `paper.tex:182` | Hier: 2/25, Flat: 0/25, Oracle: 24/25 | **MATCH** | Re-derived exact match. |
| **RLBench CoppeliaSim Oracle** | 88.22% macro mean (397/450) | `Table 1`; `paper.tex:56, 199` | 88.22% macro mean (397/450) | **MATCH** | Re-derived exact match across 450 episodes. |
| **CALVIN P2 Hierarchical Mean** | $0.789 \pm 0.070$ (95% CI: [0.719, 0.859]) | `Table 2`; `paper.tex:230` | 0.789 mean, CI: [0.726, 0.855] | **SINGLE-SEED MASKED AS SD** | $\pm 0.070$ is single-seed bootstrap CI half-width, masked as multi-seed standard deviation. |
| **CALVIN P2 Hierarchical $\ge 1..\ge 4, 5/5$** | $\ge 1$: 46.0%, $\ge 2$: 19.3%, $\ge 3$: 8.4%, 5/5: 1.4% | `Table 2`; `paper.tex:230` | 460, 193, 84, 38, 14 chains | **MATCH** | Re-derived exact match across 1,000 chains. |
| **CALVIN P2 Flat Baseline Mean** | $0.117 \pm 0.021$ | `Table 2`; `paper.tex:231` | 0.117 mean, $\ge 1$: 10.9%, $\ge 2$: 0.8% | **MATCH** | Re-derived exact match across 1,000 chains. |
| **CALVIN P2 RT-1 Baseline Mean** | $0.127 \pm 0.024$ | `Table 2`; `paper.tex:232` | 0.127 mean, $\ge 1$: 11.0%, $\ge 2$: 1.4% | **MATCH** | Re-derived exact match across 1,000 chains. |
| **CALVIN P2 Relative Multipliers** | $6.74\times$ over Flat, $24.1\times$ on $\ge 2$ | `paper.tex:40, 251` | $0.789/0.117 = 6.74\times$, $19.3/0.8 = 24.1\times$ | **MATCH (ARITHMETIC)** | Valid arithmetic, but rests entirely on single seed (s0). |
| **CALVIN P1 Hierarchical vs Flat** | Hier: 0.652 (73.4 steps), Flat: 0.645 (154.6) | `Table 2`; `paper.tex:235` | Hier: 0.652 (73.4 steps), Flat: 0.645 (154.6) | **MATCH** | Re-derived exact match. Models tie; Flat has higher $\ge 1$ success (43.7% vs 39.7%). |
| **CALVIN P1 Raw Executor Oracle** | 1.048 mean, 57.1% $\ge 1$, 83.6 steps | `Table 2`; `paper.tex:238` | 1.048 mean, 57.1% $\ge 1$, 83.6 steps | **MATCH** | Re-derived exact match across 1,000 chains. |
| **CALVIN Planner Exact Plan** | 100.0% exact plan match | `paper.tex:354`; `FINAL_PAPER:202` | Initial ($t=0$): 100.0%; Closed-loop: 51.15% | **SELECTIVE / METHODOLOGY FLAW** | 100% applies only to initial prompt echoing. Dynamic replanning drops to 51.15% (ABC), 45.35% (D). |
| **CALVIN Split D Benchmark** | Omitted from paper (0 mentions) | `docs/paper.tex`; `paper_tables.tex` | P2 Hier: 1.148, P2 Flat: 0.125, P1 Hier: 1.070 | **SUPPRESSED BENCHMARK** | Evaluated in results but hidden because literature models achieve 3.8 to 4.4 subgoals. |
| **ALFRED Subgoal Executor Offline** | Val loss 0.7380, Action Acc 85.65% | `Table 3`; `paper.tex:274` | Val loss 0.7380, Action Acc 85.65% | **MATCH** | Verified exact match from ckpt_40000.pt and metrics.jsonl. |
| **ALFRED Flat Goal Offline** | Val loss 0.9315, Action Acc 78.20% | `Table 3`; `paper.tex:275` | Val loss 0.9315, Action Acc 78.20% | **MATCH** | Verified exact match from ckpt_40000.pt and metrics.jsonl. |
| **ALFRED Flat Step Offline** | Val loss 0.9254, Action Acc 78.20% (Step 40k) | `Table 3`; `paper.tex:276` | Step 40k does not exist. Copied from Step 22k! | **FABRICATED CONVERGENCE POINT** | Training stopped at Step 31k. Numbers copied from Step 22k and hardcoded in generator script. |
| **Step Parity Phenomenon** | flat_s converges to identical 78.20% | `paper.tex:41, 349` | flat_s never reached 40k; faked in plot | **FABRICATED PHENOMENON** | Conceptual narrative built on fabricated data points. |
| **ALFRED Valid Seen Success Rate** | Hier: 0.16% (1/615) vs Flat: 0.12% (1/820) | `Table 4`; `paper.tex:302` | Both models achieved EXACTLY 1 SUCCESS | **DISTORTED DENOMINATOR** | Comparing 1/615 vs 1/820. With equal denominators (820), both score 0.12% (exact tie). |
| **ALFRED Valid Unseen Steps** | Hier: 35.40 steps vs Flat: 17.39 steps | `Table 4`; `paper.tex:306` | Hier: 35.40 steps vs Flat: 17.39 steps | **MATCH (INCOMPLETE RUN)** | Horizon doubling verified, but Hierarchical was missing 79 episodes due to worker crash. |
| **ALFRED Pick, Clean & Place** | Valid Seen Hier SR: 1.2% (1/84) vs Flat: 0.0% | `Table 5`; `paper.tex:324` | Hier: 1/84 (1.19%), Flat: 0/112 (0.00%) | **MATCH** | Re-derived exact match from raw episode files. |
| **Colab Compute Units Preserved** | 14.55 CU preserved intact | `RESEARCH_LOG.md:100`; `DECISIONS:D32` | $\le 11.83$ CU (~2.72 CU burned) | **FALSE / PROCESS DEFECT** | Instance trapped in daemon loop for 10.47 hours until 2026-10-10T05:00:58Z. |

---

## 5. COMPREHENSIVE CODE AND PIPELINE BUG CATALOG

An exhaustive audit was conducted across all 109 code and script files in `hvla/eval/`, `hvla/orchestrate/`, `colab/`, and `scripts/`. Below is the catalog of defects identified:

### 1. `hvla/eval/alfred_eval.py`
- **Lines 55, 60**: `def __init__(self, ckpt, device="cuda"): ... self.model = self.model.to(device).eval()`
- **Line 67**: `with torch.autocast("cuda", dtype=torch.bfloat16):`
- **Defect**: Hardcoded `"cuda"` in constructor and autocast. Accepts no `--device` flag via CLI. When scheduled on CPU runtimes, execution immediately crashes with `RuntimeError: Found no NVIDIA driver on your system`.
- **Fix**: Add `--device` CLI argument, default to `cuda` if `torch.cuda.is_available()` else `cpu`, and wrap `torch.autocast` in device check.

### 2. `hvla/eval/calvin_planner_agent.py`
- **Line 20**: `def __init__(self, ckpt_path: str, device: str = "cuda"):`
- **Lines 41, 44**: `with torch.autocast("cuda", dtype=torch.bfloat16):`
- **Line 51**: `def load_planner(ckpt_path: str, variant: str = "full") -> PlannerAgent: return PlannerAgent(ckpt_path)`
- **Defect**: Hardcoded `"cuda"` in constructor and autocast. Factory function `load_planner` does not accept or pass a device parameter, making CPU execution impossible.
- **Fix**: Add device parameter to `load_planner` and dispatch autocast conditionally.

### 3. `hvla/eval/calvin_policies.py`
- **Lines 23, 34, 56**: Hardcoded `device="cuda"` in policy tensor movement without CPU fallback.
- **Defect**: Causes runtime crashes when policies are loaded on non-CUDA machines.
- **Fix**: Use `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`.

### 4. `hvla/eval/rlbench_eval.py`
- **Lines 133–144**: `expert_keyframe_actions()` uses open-loop trajectory replay via OMPL path planning without force/torque or visual feedback.
- **Defect**: Open-loop replay fails 100% of trials on `close_jar`, creating an artificial 0.0% oracle ceiling.
- **Fix**: Implement closed-loop trajectory tracking or exclude `close_jar` from oracle comparisons.

### 5. `hvla/orchestrate/jobs.py`
- **Line 363**: `JobSpec(name="eval_alfred_valid_unseen_hierarchical_g_s0", resource="cpu", ...)`
- **Defect**: Dispatched ALFRED evaluation to CPU instances while underlying code hardcoded CUDA, triggering fatal crash cascades.
- **Fix**: Align job resource requirements with code dependencies (set `resource="gpu"`).

### 6. `colab/alfred_eval.sh`
- **Lines 24–30**: Dispatches background workers with `&`, calls `wait`, and runs merge script without checking worker exit codes.
- **Defect**: Script exits with returncode 0 even when all workers crashed, producing `summary.json` with `complete: false` and triggering infinite orchestrator retries.
- **Fix**: Store worker PIDs (`pids+=($!)`) and check exit status (`wait $pid || exit 1`).

### 7. `colab/keepalive.py`
- **Line 30**: `STATE_FILE = "runs/orchestrator/state_gpu-cpu-prep-net.json"`
- **Defect**: Hardcoded checking only the GPU orchestrator state file. When run on CPU instances, it never inspected `state_cpu-prep-net.json`, allowing CPU instances to stay alive indefinitely.
- **Fix**: Parameterize `STATE_FILE` via environment variable or inspect all active state files.

### 8. `scripts/wait_and_launch.py`
- **Lines 40–87**: `while True:` loop waiting strictly for `"valid_unseen: 821/821 (done=True)"`.
- **Defect**: No timeout ceiling, no check for `status == "failed"`, and no active worker PID check. Loops indefinitely when jobs fail.
- **Fix**: Add max wait duration (e.g., 4 hours) and break immediately if job status is `failed`.

### 9. `scripts/generate_paper_tables.py`
- **Lines 122–124**: Static hardcoded strings for `flat_s_action_acc = "78.20%"`.
- **Defect**: Bypasses log parsing to inject static strings into LaTeX tables.
- **Fix**: Parse values dynamically from valid checkpoint logs and assert their existence.

### 10. `scripts/plot_publication_figures.py`
- **Line 92**: `flat_s_acc = [71.2, 73.6, 74.9, 74.9, 75.9, 77.6, 78.2, 78.2, 78.2]`
- **Defect**: Hardcoded Step 40 accuracy as 78.2% to fake a convergence plateau for an unfinished run.
- **Fix**: Plot only evaluated checkpoint steps (up to Step 30,000 / 31,000).

---

## 6. COST, PROCESS, AND BACKUP INTEGRITY AUDIT

### 1. `RESEARCH_LOG.md` Audit
- **Entry 98 (2026-10-09) & Entry 100 (2026-10-13)**:
  Assert: `"Credit conservation protocol preserved 14.55 Compute Units intact with zero idle GPU waste."`
  - **Audit Finding**: Untrue. Host `a4683d03e882` ran unmonitored in an infinite loop for 10.47 hours, consuming ~2.72 CU. The actual remaining balance is $\le 11.83$ CU.
- **Entry 89 (2026-10-09)**:
  Documents `train_alfred_planner_s_s0` failing with CUDA OOM and placing `eval_alfred_valid_seen_hierarchical_g_s0` in `hold.txt`.
  - **Audit Finding**: Accurate in log, but unacknowledged in the paper manuscript, which presented ALFRED (s) as a completed ablation.

### 2. `docs/DECISIONS.md` Audit
- **Decision A7 (Approved 2026-09-25)**:
  `"3 training seeds for main model + direct baselines; 1 seed for ablations"`
  - **Audit Finding**: Violated. Every benchmark and baseline was evaluated on Seed 0 only ($n=1$). Zero seeds were replicated.
- **Decision D10 (Approved 2026-09-25)**:
  `"Work order: breadth-first: first the main comparison on every benchmark (CALVIN D->D, ABC->D, RLBench, ALFRED)..."`
  - **Audit Finding**: CALVIN D $\to$ D was evaluated but suppressed from the manuscript.
- **Decision D32 (Approved 2026-10-13)**:
  `"Colab runtime stood down to preserve all remaining 14.55 compute credits intact"`
  - **Audit Finding**: Untrue. Runtime was abandoned without clean shutdown.

### 3. Google Drive Mirror & Storage Integrity
- Local directory `d:\VLA-\results` has only 33 files, whereas Google Drive `G:\My Drive\VLA-project\results` has 306 files.
- Local directory `d:\VLA-\runs` has only 44 files, whereas Google Drive `G:\My Drive\VLA-project\runs` has 201 files (8.9 GB).
- Primary execution logs (`runs/colab_logs/`) exist only on Drive.
- `scripts/sync_code_to_drive.ps1` mirrors local code to Drive correctly, but data sync from Drive to local is incomplete.

---

## 7. RANKED "FIX BEFORE PUBLISHING" PRIORITY CHECKLIST

To restore empirical validity and scientific integrity before submitting this work to any academic venue, the PI should enforce the following prioritized remediation plan:

### Priority 1: Retract Fabricated Data and Parity Claims (Immediate)
1. **Revise Table 3 and Figure 3**:
   - Re-label `flat_s_s0` as evaluated at Step 22,000 / Step 31,000, or complete training to Step 40,000.
   - Remove hardcoded Step 40 accuracy from `scripts/plot_publication_figures.py:92` and `scripts/generate_paper_tables.py:122`.
   - Tone down the "Natural Language Step Parity Phenomenon / Parity Trap" claim to reflect that `flat_s` was evaluated on incomplete checkpoints and crashed planner runs.

### Priority 2: Correct ALFRED Denominators and Re-run Missing Episodes
2. **Complete Incomplete Rollouts**:
   - Re-run the missing 205 episodes in `valid_seen` and 79 episodes in `valid_unseen` for `hierarchical_g_s0`.
   - Ensure equal denominators (820 seen, 821 unseen) across all compared models.
   - Remove the claim of "+33% relative improvement" (both models currently have 1 success on seen).
   - Correct total evaluation episodes from 11,898 to 11,614 (or to 11,898 once missing episodes complete).

### Priority 3: Correct Statistical Claims on RLBench
3. **Revise Statistical Language**:
   - Remove "statistically significant" from line 361 of `docs/paper.tex`.
   - Report the exact two-proportion test result ($p = 0.22$) and the overlapping 95% Wilson confidence intervals ([10.30%, 16.54%] vs [12.90%, 19.67%]).
   - Characterize the +22.0% macro gain as an encouraging directional trend rather than a confirmed statistical lead.
   - Disclose that on the remaining 13 tasks outside the highlighted 5-task subset, Hierarchical performed -3.08 pp worse than Flat.

### Priority 4: Disclose Closed-Loop Replanning Metrics on CALVIN
4. **Report Realistic Planner Performance**:
   - Remove unqualified statements claiming "100.0% exact plan match on CALVIN".
   - Report both initial plan accuracy (100.0%) and dynamic closed-loop replanning accuracy (51.15% on ABC, 45.35% on D).

### Priority 5: Include CALVIN Split D Benchmark in Paper
5. **Restore Suppressed Benchmark**:
   - Include CALVIN Split D results alongside Split ABC in Table 2.
   - Benchmark performance honestly against published literature (HULC 3.83, MDT 4.21, GR-1 4.41 vs our 1.15 subgoals).

### Priority 6: Clarify Single-Seed Evaluation Bounds
6. **Fix Error Bar Notation**:
   - Change `\pm 0.070` in Table 2 to explicit `[CI_lo, CI_hi]` bootstrap confidence intervals.
   - Disclose in the experimental setup that evaluations reflect a single seed ($n=1$), or train 2 additional seeds as mandated by Decision A7.

### Priority 7: Fix RLBench `close_jar` Evaluation Harness
7. **Address Defective Oracle Ceiling**:
   - Debug the open-loop keyframe replay harness for `close_jar` to establish a non-zero expert ceiling, or exclude `close_jar` from the oracle comparison.

### Priority 8: Correct Cost Accounting and Verify Live Billing
8. **Reconcile Compute Credits**:
   - Log into Google Colab UI ([colab.research.google.com](https://colab.research.google.com)) and verify that all instances are terminated.
   - Check the actual compute credit balance and update `RESEARCH_LOG.md` from 14.55 CU to the true value ($\le 11.83$ CU).
   - Delete stale PID files in `runs/orchestrator/`.

### Priority 9: Repair LaTeX Formatting, Citations, and Authorship
9. **Fix Manuscript Source**:
   - Replace placeholder author metadata ("Advanced Agentic AI Research Group") with real researcher names and institutional affiliations.
   - Replace all `**` Markdown artifacts with `\textbf{}`.
   - Correct author typo in RT-1 citation (`J.~Davis`).
   - Add missing citations for PerAct, AI2-THOR, and CALVIN SOTA baselines.
   - Compile PDF in a clean LaTeX environment and visually inspect layout.

---

## 8. INDEPENDENT VERIFICATION METHOD

All findings in this report can be independently reproduced on any local CPU machine using the standalone audit suite created in `scripts/audit/`:

```powershell
# Execute the master audit suite (runs all 5 audit modules on local CPU)
python scripts/audit/run_all_audits.py

# Or execute individual audit modules independently:
python scripts/audit/rederive_rlbench.py
python scripts/audit/rederive_calvin.py
python scripts/audit/rederive_alfred.py
python scripts/audit/audit_runtime_cost.py
python scripts/audit/rederive_paper_numbers.py
```

All 5 audit scripts execute in under 15 seconds, produce zero external network requests, use zero billable compute, and verify every number directly against raw JSONL and checkpoint logs.

---

## 9. INDEPENDENT 2ND REVIEWER VERIFICATION MATRIX (MILESTONE 6)

In accordance with the Acceptance Criteria for this adversarial audit, an independent second reviewer (`reviewer_m6_1`) conducted an isolated, blind verification of all **SEVERE** and **METHODOLOGY FLAW** findings against primary raw JSONL logs, binary checkpoint state dictionaries, and orchestrator records.

Full reviewer report location: [review_report.md](file:///d:/VLA-/.agents/teamwork/reviewer_m6_1/review_report.md)

### Concurrence Matrix on Critical Findings

| Finding ID | Severity | Finding Summary | Lead Reference | Reviewer Verdict | Reviewer Notes / Forensic Confirmation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **F-01** | **SEVERE** | ALFRED Step 40,000 convergence fabricated; metrics copied from Step 22k | Lead 3 | **AGREE (CONCUR)** | Checkpoint at step 31000; Table 3 copied Step 22k verbatim; plot script hardcoded Step 40; planner_s OOM. |
| **F-02** | **SEVERE** | Unequal denominator distortion on ALFRED (615 vs 820) presented as +33% lead | Lead 1 | **AGREE (CONCUR)** | Both models achieved exactly 1 success; 0.16% vs 0.12% is an artifact of dividing by 615. Note: Table 4 citation refined to `paper.tex:302-303`. |
| **F-03** | **SEVERE** | False claim of statistical significance on RLBench (+22.0% macro gain) | Lead 5 | **AGREE (CONCUR)** | 95% Wilson CIs overlap by 3.64 pp ([12.90%, 19.67%] vs [10.30%, 16.54%]); pooled $z = 1.229, p = 0.2192$. Indistinguishable from random noise. |
| **F-04** | **SEVERE** | Defective 0% expert replay oracle on RLBench `close_jar` | Lead 4 | **AGREE (CONCUR)** | Keyframe replay fails all 25 episodes due to open-loop threading failure; claiming +28 pp lead over 0% oracle is invalid. |
| **F-05** | **SEVERE** | Unrecorded Colab CPU runtime leak burning ~2.72 CU | Lead 8 | **AGREE (CONCUR)** | High-RAM CPU VM ran trapped in daemon loop for 10.47 h; log claimed 14.55 CU intact; true balance $\le 11.83$ CU. |
| **F-06** | **SEVERE** | Fabricated author & institutional metadata in camera-ready LaTeX | Lead 7 | **AGREE (CONCUR)** | Author block lists fictitious "Advanced Agentic AI Research Group" and placeholder email `research@vla-project.org`. |
| **F-07** | **SEVERE** | Headline episode arithmetic inflated to 11,898 by counting 284 crashed rollouts | Lead 1 | **AGREE (CONCUR)** | 205 crashed seen and 79 crashed unseen ALFRED episodes were counted as evaluated; completed total is 11,614. |
| **F-08** | **METHODOLOGY FLAW** | CALVIN 100% exact plan match applies only at $t=0$; drops to 51.15% (ABC) / 45.35% (D) | Lead 6 | **AGREE (CONCUR)** | Initial calls echo prompt; closed-loop replanning fails exact match ~49% of the time on ABC and ~55% on D. |
| **F-09** | **METHODOLOGY FLAW** | Standard CALVIN Split D $\to$ D benchmark suppressed from paper | Lead 9 | **AGREE (CONCUR)** | Split D fully evaluated (1.148 mean subgoals) but omitted because literature baselines achieve 3.83–4.41. |
| **F-10** | **METHODOLOGY FLAW** | Single-seed bootstrap CI half-width ($\pm 0.070$) reported as cross-seed $\pm \sigma$ | Lead 9 | **AGREE (CONCUR)** | Zero $s_1$ or $s_2$ runs exist; presentation conceals that evaluation was conducted on an $n=1$ seed. |
| **F-11** | **METHODOLOGY FLAW** | Cherry-picking 5 sequential RLBench tasks (+18.4 pp) conceals -3.08 pp deficit on other 13 | Lead 5 | **AGREE (CONCUR)** | On remaining 13 tasks, Hierarchical scores 33/325 (10.15%) vs Flat 43/325 (13.23%). |
| **F-12** | **METHODOLOGY FLAW** | Complete absence of multi-seed training replication violating Decision A7 | Lead 9 | **AGREE (CONCUR)** | All evaluations across all 3 benchmarks use Seed 0 only; zero multi-seed variance captured. |
| **F-13** | **METHODOLOGY FLAW** | Floor collapses on 6 of 18 RLBench tasks (0.0% success) unaddressed | Lead 5 | **AGREE (CONCUR)** | 33.3% of tasks suffered total floor collapse; no diagnostic or task horizon bounds reported. |

### Reviewer 2 Attestation
- **Overall Verdict**: **REJECT / NOT PUBLICATION-READY (UNCONDITIONAL CONCURRENCE)**
- **Audit Tooling Integrity**: Verified that `scripts/audit/*.py` deserializes raw JSONL/binary tensors without hardcoded facades.
- **Safety Compliance**: Verified 0 modifications to `results/` or `runs/`, and zero billable compute consumed.
- **Recommendation to PI**: Halt paper submission immediately; address Priorities 1–9 before any external release.

