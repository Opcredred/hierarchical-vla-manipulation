# ALFRED pipeline review (2026-09-26, Entry 43): D19 = both settings (g, s), D20 = 40k × 64

The pipeline was written unreviewed by another session (Entry 36). Reviewed files: `hvla/alfred/{common,render,store,planner_data}.py`,
`hvla/models/alfred_executor.py`, `hvla/train/train_alfred_executor.py`, `hvla/eval/alfred_eval.py`,
`colab/alfred_{render,eval}.sh`, and `alfred_main()` in `hvla/orchestrate/jobs.py` (read only).
Official references: `third_party/alfred` @ f91f4c0 (`models/eval/eval_task.py`, `models/eval/eval.py`, `env/thor_env.py`).

## 1. Verdict on the existing code

**Sound; no change needed:**
- **`render.py`** follows the official replay (A6): reset → `restore_scene` → `init_action` → `set_task(dense)` →
  expert `api_action`s. Frames are saved before each action and once at the end. Failed / non-goal replays are
  flagged. The job is resumable and parallel.
- **`store.py` / `planner_data.py`:** sample and label construction are correct.
- **`alfred_eval.py`** matches `EvalTask.evaluate`:
  - setup is identical to `Eval.setup_scene`;
  - `max_steps` 1000, `max_fails` 10, `va_interact(smooth_nav=False)`, dense transition reward;
  - SR / GC / PLW formulas and `get_metrics` are verbatim;
  - the one documented deviation is `t = max(t, 1)`: the official code raises ZeroDivisionError at t = 0 and
    silently drops the episode.
- **Mask handling:** the 16×16 grid is upsampled to 300×300 → `va_interact` picks the object by IoU against THOR's
  instance masks, as in the official code.
- **Resumability:** per episode (JSONL, skip done), per trajectory (render), and `ckpt_last.pt` (training).
- **py3.8-safe:** the code that runs in the `alfred` env (`common`, `render`, `alfred_eval`).

## 2. Bugs found and fixed

| # | file | what | why it matters |
|---|---|---|---|
| 1 | `hvla/train/train_alfred_executor.py` (docstring, `shift_frame_and_mask`, train loop) | **No augmentation**, "mask labels are pixel-aligned". The approved CALVIN recipe (D3) uses DrQ random shift. Added a label-consistent shift: the 300 px frame is replicate-padded by 15 px (5%) and randomly cropped, and the 16×16 soft mask label is translated by the same content shift (`affine_grid` + bilinear `grid_sample`, zeros outside). Flag `--shift-pad` (0 = off) | Without it the RLBench executor overfit: val patch accuracy 0.64 vs train 1.00 (Entry 42). Test: the label follows the object (L1 1.43 vs 2.79 unshifted, mass error 0.9%, peak within 1 cell 16/16) |
| 2 | `hvla/models/planner.py` `generate`; `hvla/train/train_planner.py` (`--max-src-len`, `--max-tgt-len`) | **Planner target cap 80 tokens**, and decoding also stopped at 80 tokens. **10.4% of ALFRED plans exceed 80 tokens** (p90 82, max 135; measured with the flan-t5 tokenizer on 164 trajectories / 517 annotations) | Long plans were truncated in training and never ended with `[END]` at inference. This affects the goal-only setting too. `generate` now defaults to the config's `max_tgt_len`; CALVIN/RLBench checkpoints keep 80, so they are unchanged |
| 3 | same | **Planner source cap 192 tokens**: in setting (s), goal + steps + memory is p99 289, max 396 tokens (10.6% over the cap) | Truncation cuts the END of the source, i.e. the memory and `plan:` tail. ALFRED (s) planners use `--max-src-len 448` |
| 4 | `hvla/models/alfred_executor.py` (`text_max_len`, `FrozenTextEncoder(..., max_len=)`) | **MiniLM text cap 48 tokens**: the flat (s) input (goal + steps) is p50 73, p99 204, max 303 tokens → **88.6% truncated** | The (s) flat baseline would not have seen most of its steps (unfair to the flat arm). All ALFRED models now use 320; padding is per batch, so short texts cost nothing |
| 5 | `hvla/alfred/store.py` | `ALFREDDataset` never stored `text_mode` (latent; needed by the new goal_steps mode) | Fixed together with D19 |

## 3. D19 extension (both language settings)

- **`hvla/alfred/common.py`:** `LANGS = ("g", "s")`, `lang_text(goal, steps, lang)`.
  - g = task_desc;
  - s = `task_desc + " Steps: " + " ".join(high_descs)`, whitespace-normalised.
- **`store.py`:** `trajs.json` also keeps `steps` (the `high_descs` of every annotation, aligned with `goals`).
  - `stats.json` counts `annotations_steps_mismatch`: 0 of 517 in the local + valid_seen sample; mismatches are
    kept, not dropped.
  - New text mode `goal_steps` (flat, s). Goal and steps always come from the same annotation.
- **One shared executor for g and s:** its input is the PDDL sub-goal in both settings. Only the planner and the
  flat baseline differ.
- **`planner_data.py --lang g|s`** → `data/alfred/planner/alfred_<lang>_{training,validation}.jsonl` + `_vis.npz`.
  Targets and frames are identical in both settings; writes are atomic, and `_validation_vis.npz` is written last
  (the done artefact).
- **`alfred_eval.py --lang g|s`:**
  - the planner and the flat agent read `lang_text(...)`; `goal_instr` in the record stays the official task_desc;
  - every record carries `lang`; resume and merge ignore records of the other setting;
  - `summary.json` has `lang`.
- **`colab/alfred_eval.sh`** passes `--lang` to the merge.
- **Output names:**
  - runs: `runs/alfred/{executor_s0, flat_g_s0, flat_s_s0, planner_g_s0, planner_s_s0}`;
  - results: `results/alfred/<split>/<agent>_<g|s>_s0`.

## 4. Replacement text for `alfred_main()` in `hvla/orchestrate/jobs.py`

```python
def alfred_main(seed=0, steps=40000):
    """ALFRED main comparison (D10 stage 1d): hierarchical (planner + sub-goal executor) vs the flat baseline (the same
    executor network given the language instruction), in BOTH D19 language settings, reported separately:
    'g' = goal only (task_desc), 's' = goal + step-by-step high_descs. One executor (PDDL sub-goal input) is shared by
    both settings; planner and flat are trained per setting. D20: executor and flat 40k x 64 each; planner 3 epochs
    (T5 caps raised for ALFRED: target 160 tokens, source 192 (g) / 448 (s); docs/ALFRED_REVIEW.md). Frames
    re-rendered with the official replay (A6) straight into Drive. The training store is rebuilt on the local SSD in
    each session that still trains on it; only its stats.json is kept on Drive (the eval's sub-goal timeout).
    Colab only (THOR 2.1.0 players on Xvfb :99)."""
    if not COLAB:
        return []
    r, res = "runs/alfred", "results/alfred"
    ex = f"{r}/executor_s{seed}"
    fl = {lang: f"{r}/flat_{lang}_s{seed}" for lang in ("g", "s")}
    pl = {lang: f"{r}/planner_{lang}_s{seed}" for lang in ("g", "s")}
    store = os.path.join(paths.FAST, "data", "alfred", "store", "train")
    stats_drive = os.path.join(paths.DATA, "alfred", "store", "train")
    planner_dir = os.path.join(paths.DATA, "alfred", "planner")
    pdata = {lang: os.path.join(planner_dir, f"alfred_{lang}_validation_vis.npz") for lang in ("g", "s")}
    consumers = [f"{ex}/ckpt_{steps}.pt"] + [f"{fl[l]}/ckpt_{steps}.pt" for l in ("g", "s")] + list(pdata.values())
    src_len = {"g": "192", "s": "448"}
    jobs = [
        dict(name="render_alfred_train", resource="prep", deps=["download_alfred_json"],
             done=exists(os.path.join(paths.ALFRED_RENDERS, "train.complete")),
             cmd=["bash", f"{REPO}/colab/alfred_render.sh", "train", "3"]),
        dict(name="build_alfred_store_train", resource="prep", deps=["render_alfred_train"],
             done=lambda: os.path.exists(os.path.join(store, ".complete")) or all(exists(c)() for c in consumers),
             cmd=["bash", "-c", f"python3 -m hvla.alfred.store train && mkdir -p '{stats_drive}' && "
                                f"cp {store}/stats.json '{stats_drive}/'"]),
        dict(name=f"train_alfred_executor_s{seed}", resource="gpu", deps=["build_alfred_store_train"],
             done=exists(consumers[0]),
             cmd=py("train", "-m", "hvla.train.train_alfred_executor", "--text-mode", "subgoal", "--seed", str(seed),
                    "--steps", str(steps), "--workers", "4", "--shift-pad", "15", "--out", ex)),
    ]
    for lang, mode in (("g", "goal"), ("s", "goal_steps")):
        jobs += [
            dict(name=f"alfred_planner_data_{lang}", resource="gpu", deps=["build_alfred_store_train"],
                 done=exists(pdata[lang]), cmd=py("train", "-m", "hvla.alfred.planner_data", "--lang", lang)),
            dict(name=f"train_alfred_flat_{lang}_s{seed}", resource="gpu", deps=["build_alfred_store_train"],
                 done=exists(f"{fl[lang]}/ckpt_{steps}.pt"),
                 cmd=py("train", "-m", "hvla.train.train_alfred_executor", "--text-mode", mode, "--seed", str(seed),
                        "--steps", str(steps), "--workers", "4", "--shift-pad", "15", "--out", fl[lang])),
            dict(name=f"train_alfred_planner_{lang}_s{seed}", resource="gpu", deps=[f"alfred_planner_data_{lang}"],
                 done=exists(f"{pl[lang]}/ckpt_last.pt"),
                 cmd=py("train", "-m", "hvla.train.train_planner", "--split", f"alfred_{lang}", "--planner-dir", planner_dir,
                        "--max-src-len", src_len[lang], "--max-tgt-len", "160", "--seed", str(seed), "--out", pl[lang])),
        ]

    def complete(out):
        def f():
            p = os.path.join(ROOT, out, "summary.json")
            return os.path.exists(p) and bool(json.load(open(p)).get("complete"))
        return f
    for lang in ("g", "s"):
        for split in ("valid_seen", "valid_unseen"):
            for name, deps, extra in (
                    ("hierarchical", [f"train_alfred_executor_s{seed}", f"train_alfred_planner_{lang}_s{seed}"],
                     ["--executor", f"{ex}/ckpt_{steps}.pt", "--planner", f"{pl[lang]}/ckpt_last.pt"]),
                    ("flat", [f"train_alfred_flat_{lang}_s{seed}"], ["--executor", f"{fl[lang]}/ckpt_{steps}.pt"])):
                out = f"{res}/{split}/{name}_{lang}_s{seed}"
                jobs.append(dict(name=f"eval_alfred_{split}_{name}_{lang}_s{seed}", resource="cpu", deps=deps,
                                 done=complete(out),
                                 cmd=["bash", f"{REPO}/colab/alfred_eval.sh", "--split", split, "--agent", name,
                                      "--lang", lang, *extra, "--out", out, "--nw", "4"]))
    return jobs
```

- The hold prefixes in `runs/orchestrator/hold.txt` (`render_alfred`, `build_alfred`, `alfred_`, `train_alfred`,
  `eval_alfred`) still match every new job name. Release them after the smoke test.
- The old names `train_alfred_flat_s0` / `train_alfred_planner_s0` / `eval_alfred_*_s0` disappear from the
  registry (they never ran).
- **Concurrency with `--slots gpu=2,cpu=2,prep=2`:**
  - render and store are sequential on prep (store depends on render);
  - on gpu, any two of {executor, flat_g, flat_s, planner_data_g/s, planner_g/s} can run together;
  - on cpu, two ALFRED evals at a time.
- **Registry order = priority:**
  - executor → planner_data_g → flat_g → planner_g → planner_data_s → flat_s → planner_s;
  - so the (g) comparison completes first (breadth-first).
  - The (g) evals become runnable after executor + planner_g + flat_g.

## 5. Colab smoke-test plan (run before releasing the hold)

1. **Render:**
   `bash colab/env.sh alfred -m hvla.alfred.render --split valid_seen --limit 3 --out /content/alfred_smoke`.
   - Expect 3 `.npz` files, and `replay_goal_satisfied` true in each meta.
   - Time it: the s/traj figure decides the full train render time.
2. **Store:**
   `HVLA_ALFRED_STORE=/content/alfred_smoke_store python3 -c "import hvla.paths as p; p.ALFRED_RENDERS='/content/alfred_smoke'; from hvla.alfred import store; store.build_store('valid_seen')"`.
   - Expect `stats.json` with 3 trajectories, `annotations_steps_mismatch` 0 and `excluded` all 0.
3. **Trainer pilot:**
   `python3 -m hvla.train.train_alfred_executor --split valid_seen --text-mode goal_steps --pilot 100 --out /content/pilot_alfred`,
   with `HVLA_ALFRED_STORE=/content/alfred_smoke_store`.
   - Expect the loss to fall; note `samples_per_s`.
   - Repeat with `--text-mode subgoal`.
4. **Planner data + pilot:**
   `python3 -m hvla.alfred.planner_data --split valid_seen --lang s --out /content/alfred_smoke_planner`,
   then `python3 -m hvla.train.train_planner --split alfred_s --planner-dir /content/alfred_smoke_planner --train-part training --val-part training --max-steps 50 --max-src-len 448 --max-tgt-len 160 --out /content/pilot_planner`.
   - With 3 trajectories, the validation part may be empty; use `--val-part training`.
5. **Eval:** 2 episodes, with a pilot checkpoint:
   `bash colab/env.sh alfred -m hvla.eval.alfred_eval --split valid_seen --agent flat --lang s --executor /content/pilot_alfred/ckpt_last.pt --out /content/alfred_eval_smoke --nw 1`.
   - Stop it after 2 episodes, then `--merge` with `--lang s`.
   - Expect records with `lang: "s"`, a stop reason, and a summary with SR/GC fields.
   - The pilot trainer does not save checkpoints (`--pilot`), so for this step run 200 real steps with a throwaway
     `--out`.

**Rough estimates to confirm with the smoke test:**

| stage | estimate | basis |
|---|---|---|
| render | ~6,574 train trajectories × ~50 steps | THOR 2.1.0 on Xvfb (software GL) ~0.2–0.4 s/step → ~10–25 s/traj → **~6–15 h with 3 workers**. The biggest unknown: measure first; more workers if the CPU is free |
| store | ~10 GB of JPEG frames | ~20–40 min (16 parallel Drive readers) |
| executor / flat | 40k × 64 = 2.56 M samples each | at ~300–350 samples/s ≈ **2–2.5 h per model**, 3 models; GPU-bound, so 2 in parallel give the same total (~6–7 h GPU) |
| planner | ~6.5k trajectories × ~8 calls × ~3 annotations ≈ 150k examples × 3 epochs / 32 ≈ 14k steps | (g) ~2.5 h at the CALVIN rate; (s) longer sources, ~3–4 h |
| eval | valid_seen / valid_unseen ≈ 820 episodes each | up to 1000 steps, ~30–60 s per episode with 4 workers ≈ **2–3 h per eval; 8 evals ≈ 16–24 h**, or ~8–12 h with cpu=2 |

## 6. Open risks / items for the PI

1. **Premature `done` (Entry 43).** ALFRED uses the CALVIN done recipe: one positive per segment (the frame after
   its last action), pos_weight 4, weight 0.5. On CALVIN, premature `done` ended 84% of failed P1 chains.
   - In ALFRED, a false `done` makes the **flat** agent STOP (fatal), while the hierarchical agent re-plans (fatal
     only if the planner then returns `[END]`).
   - The recipe is kept (CALVIN parity). The val metric `done_acc` is logged; check it, and the stop-reason
     histogram in `summary.json`, before interpreting results.
   - Any threshold or calibration change is the same PI decision as for CALVIN.
2. **Compute:** eval (8 × ~2–3 h) and render (6–15 h) dominate. If the budget is tight, options are (a) (s) on
   valid_seen only, or (b) render with more workers. Both are PI decisions.
3. **ALFRED (s) is a segmentation test for the planner** (the steps align 1:1 with the PDDL sub-goals: 0 mismatches
   in 517 annotations), the same caveat as CALVIN P2. Report it next to (g), as D19 says.
4. The mask label is a pooled 16×16 grid, translated by sub-cell amounts under augmentation (edge blur; the object
   identity is preserved, see the test). Exact alternative: store full-resolution masks, a store-format change.

## 7. Files changed (laptop; not synced)
- `hvla/alfred/common.py`, `hvla/alfred/store.py`, `hvla/alfred/planner_data.py`;
- `hvla/models/alfred_executor.py`, `hvla/train/train_alfred_executor.py`, `hvla/eval/alfred_eval.py`,
  `colab/alfred_eval.sh`;
- `hvla/models/planner.py` (`generate` default = config cap), `hvla/train/train_planner.py` (`--max-src-len`,
  `--max-tgt-len`; defaults unchanged, so CALVIN/RLBench runs are identical);
- new: `hvla/tests/test_alfred_pipeline.py`, `docs/ALFRED_REVIEW.md`.
- Tests: `D:\VLA-\.venv\Scripts\python -m hvla.tests.test_alfred_pipeline` → ALFRED PIPELINE TESTS PASSED; all
  changed files py_compile.

## 8. Status after integration (main agent, 2026-09-26 ~16:00 UTC)
- §4's `alfred_main()` is integrated into `hvla/orchestrate/jobs.py` (17 jobs). The ALFRED prefixes in `hold.txt` are
  still ACTIVE.
- `hvla/eval/alfred_eval.py` gained `--limit N` (smoke tests only; the summary stays incomplete). §5 step 5 should use
  `--limit 2` (there is no `--episodes` flag).
- Colab smoke test, with the CPU fully loaded by other jobs:

  | step | result |
  |---|---|
  | render (3 valid_seen trajectories) | OK: goal satisfied, 0 failed actions |
  | store | OK: 0 exclusions, 0 annotation/step mismatches |
  | executor trainer pilots (goal_steps, subgoal) | OK: the loss falls, a checkpoint is written |
  | `planner_data --lang s` | OK |
  | eval smoke (flat, (s), 2 episodes) | launched; its output was not inspected before the runtime was disconnected (re-run it) |

- **Blocker:** rendering takes ~3.7 s/frame (software GL: the Colab VM has NVIDIA driver 580.82.07 but no NVIDIA
  GLX). The fix proposed to the PI is `docs/FUTURE_PLAN.md` Q1 (GPU-backed Xorg from the extracted official driver
  package); it needs explicit PI permission.
