# Cover Letter — *Autonomous Intelligent Systems* (Springer Nature)

**Date:** December 16, 2026

**To:**  
Prof. Jie Chen  
Editor-in-Chief, *Autonomous Intelligent Systems*  
Springer Nature / Tongji University

**Subject:** Original Research Article Submission — *"Long-Horizon Robotic Manipulation via Hierarchical Planner–Executor Factorization: A Controlled Multi-Benchmark Evaluation of Vision–Language–Action Architectures"*

---

Dear Professor Chen and Editorial Board,

Please consider my original research manuscript, **"Long-Horizon Robotic Manipulation via Hierarchical Planner–Executor Factorization: A Controlled Multi-Benchmark Evaluation of Vision–Language–Action Architectures,"** for publication in *Autonomous Intelligent Systems* (ISSN: 2730-616X). I am the sole author of this work.

Recent articles published in *Autonomous Intelligent Systems*—including evaluations of modular versus end-to-end autonomy in simulation (Passos Morgado et al., 2025), language-driven adaptive control (Xu et al., 2025, *ChatMPC*), and architectural separation of concerns between LLM reasoning layers and execution layers (Schall, 2026)—highlight the central engineering challenge of coupling high-level semantic reasoning with reliable closed-loop control. This manuscript contributes a controlled, compute-matched empirical and diagnostic investigation of this exact principle in long-horizon embodied robotic manipulation.

Rather than claiming leaderboard state-of-the-art against large-scale play-pretrained models, this study isolates the structural effect of hierarchical planner–executor factorization under identical low-level executor capacity and single-GPU compute across **28,564 audited closed-loop policy rollouts (31,014 total evaluated episodes)** spanning three distinct robotics benchmarks:
1. **RLBench PerAct-18 (3 random seeds, $N=1,350$ episodes/architecture):** Hierarchical execution achieves a consistent positive margin on every seed ($17.33\% \pm 1.24\%$ vs. $13.48\% \pm 1.27\%$, $+28.59\%$ relative, pooled $z = 2.77, p = 0.0056$), concentrated on multi-stage sequential tasks.
2. **CALVIN Splits ABC$\to$D and D$\to$D (16,600 closed-loop chains):** Under unsegmented compound instructions (Protocol P2), hierarchical control achieves $6.74\times$ higher completion on Split ABC and reaches $1.572$ mean subgoals on Split D with zero-retraining termination-gate calibration ($12.58\times$ over flat; 70 full 5/5 chains; closing $50.8\%$ of the oracle-subgoal gap under P1). Controlled ablations confirm that omitting the planner's completed-subgoal memory buffer collapses $\ge 2$-stage chaining from $27.4\%$ to $2.0\%$.
3. **ALFRED (6,564 completed Seen/Unseen episodes across Goal-only and Step-by-Step tracks):** Subgoal conditioning improves offline action accuracy by $+7.45$ pp ($85.65\%$ vs. $78.20\%$) and outperforms matched flat baselines on Micro Goal-Condition Success Rate across all four split/track pairs (up to $7.08\%$ unseen), while revealing *Natural Language Step Parity* in monolithic policies and quantifying the low-level physical affordance bottleneck ($>84\%$ terminations from simulator interaction failures).

To maximize transparency and reproducibility, all source code, training configurations, 31,014 raw rollout logs, and a 25-second CPU-only verification suite (`scripts/audit/run_all_audits.py`) that independently re-derives every table entry and statistical test are openly released under the Apache-2.0 license at **https://github.com/Opcredred/hierarchical-vla-manipulation**.

I confirm that:
- This manuscript is original, has not been published previously, and is not under consideration for publication elsewhere.
- I am the sole author of this manuscript and take full responsibility for its scientific content and integrity.
- The manuscript adheres to the *Autonomous Intelligent Systems* formatting requirements (`sn-jnl` / `sn-mathphys-num`), including a concise abstract under 250 words and all mandatory Springer Nature declarations (funding, competing interests, ethics, data/code availability, author contributions, and AI-tool disclosure).
- There are no financial or non-financial conflicts of interest to declare.

Thank you for your time and consideration. I look forward to the editorial assessment and peer-review feedback.

Sincerely,

**Dhruvin Bhandari**  
Independent Researcher  
Ahmedabad, Gujarat, India  
ORCID: https://orcid.org/0009-0001-6706-5795  
Email: bhandaridhruvin7@gmail.com  
Repository: https://github.com/Opcredred/hierarchical-vla-manipulation
