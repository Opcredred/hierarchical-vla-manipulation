# Baseline Investigation: CALVIN, RLBench, ALFRED

- **Date of investigation:** 2026-09-25.
- **Spot-check (main agent, 2026-09-25):** HF repos for FLOWER (D, ABC; MIT), VLA-Adapter-Pro (MIT), X-VLA (Apache-2.0), CLIP-RT OXE-pretrained (MIT), SmolVLA (Apache-2.0), RoboVLMs (Apache-2.0) and 3D Diffuser Actor (MIT) exist as stated. HULC's README provides `download_model_weights.sh D | ABC | ABCD`.
- **Status:** investigation only; awaiting PI approval (decision D5 in `docs/DECISIONS.md`). I implemented, installed and downloaded nothing. The only fetches were small READMEs, JSON and HTML pages, plus a few HEAD requests and range requests of a few KB.
- **Sources:** every fact below was read on 2026-09-25 from the URL cited next to it: a GitHub README or code, the HF API (`https://huggingface.co/api/models/<id>`), arXiv HTML, or a project page.
- **"est."** marks our own estimate (for example, VRAM worked out from parameter count or file size). It is **not** a published figure.
- **UNVERIFIED** means we could not confirm the item from a primary source.
- **This information changes over time.** Checkpoints get moved, relicensed or deleted, HF repos get renamed (e.g. `lerobot/pi0` now redirects to `lerobot/pi0_old`), and papers get new versions with changed numbers. Re-check before depending on any row.
- **GitHub API limit:** partway through, the unauthenticated GitHub API rate limit was hit. For some repos, licences were then read from the raw `LICENSE` file instead of API metadata.

Hardware assumed throughout: RTX 4050 Laptop **6 GB VRAM**, 16 GB RAM (WSL2 ≈ 7.7 GB), no sudo.

## 0. Definitions used in this report (from the PI)

| Role | Meaning |
|---|---|
| **Direct** | We train or fine-tune it ourselves on **exactly our training data**, and evaluate it with **exactly our protocol**. This is a controlled comparison. |
| **Proxy** | A publicly available model that stands in for an unavailable one (e.g. an open VLM-based VLA for RT-2). We train or fine-tune it on our data. It must always be labelled as a proxy, never as the original. |
| **Reference** | A published checkpoint trained with its own recipe and data, possibly with extra pretraining. We evaluate it with our benchmark protocol, or only cite its published numbers. **Not controlled.** |

---

## 1. Summary tables

"Fits 6 GB" is split into train / infer. "Yes (est.)" is our estimate; only a few rows have a stated or measured figure.

### 1a. Baselines named in the proposal, and open VLA proxies

| Candidate | Proposal baseline it relates to | Public code? | Public weights? | Fits 6 GB? (train / infer) | Usable on CALVIN / RLBench / ALFRED | Proposed role | Key caveat |
|---|---|---|---|---|---|---|---|
| RT-1 official (google-research/robotics_transformer, TF) | RT-1 | Yes (Apache-2.0, archived) | Yes: TF SavedModels and RT-1-X, trained on Google/OXE robot data only | n/a | No as released (no CALVIN or RLBench checkpoint; different embodiment and action space) | **Not usable as released**; serves as the architecture reference | No PyTorch weights; no CALVIN or RLBench training |
| **RT-1, our PyTorch reimplementation** (paper + official gin config; `maruya24/pytorch_robotics_transformer` is the closest port) | RT-1 | Ports exist (Apache-2.0 / MIT) | No policy weights in any port | Yes (35M params) at small batch (est.) / yes | CALVIN yes; RLBench yes; ALFRED only with a new discrete-action + mask head | **Direct** | Label it "RT-1 (our reimplementation)". The only published CALVIN RT-1 numbers are other groups' reimplementations: ABC→D 0.90, ABCD→D 2.45. No D→D or RLBench RT-1 number exists anywhere |
| RT-2 / RT-2-X | RT-2 | No | **No** | — | — | **Not usable. Do not claim a comparison** | Closed (RT-2 page, OpenVLA paper) |
| PaLM-E | PaLM-E | No | **No** | — | — | **Not usable. Do not claim a comparison** | Closed. Open small VLMs could build a "PaLM-E-style" planner proxy (PI decision, §6) |
| **SmolVLA** (`lerobot/smolvla_base`, 450M) | RT-2 class (VLM-backbone VLA) | Yes (lerobot, Apache-2.0) | Yes (Apache-2.0) | **Plausible at reduced batch** (UNVERIFIED on 6 GB) / yes | CALVIN and RLBench after converting data to LeRobot format; ALFRED no (action space) | **Proxy (RT-2 class), controlled** | No published CALVIN or RLBench numbers to sanity-check against. The VLM is frozen by default (unlike RT-2). The paper recipe is batch 64, which will not fit |
| **CLIP-RT** (`clip-rt/clip-rt-oxe-pretrained`, ~1B ViT-H-14) | CLIP-RT | Yes (MIT) | Yes (MIT): OXE-pretrained + 4 LIBERO checkpoints | **Full FT no** (est. ≈16 GB); LoRA or frozen-tower UNVERIFIED / base est. ≈2 GB fp16 yes; CLIP-RT+ LIBERO checkpoints need **9 GB** (card) | CALVIN and RLBench only after fine-tuning (no checkpoint for either); ALFRED no | **Direct if a memory probe passes. Otherwise** a smaller-backbone **"CLIP-RT-style" reimplementation**, labelled as such | Its discrete language-motion head underperforms on continuous-action sims (authors' App. F-D). The 11.8 GB `.pt` exceeds WSL's 7.7 GB RAM. No CALVIN or RLBench results published |
| OpenVLA / OpenVLA-OFT (7.5B) | RT-2 class | Yes (MIT) | Yes (Llama-2 licence) | **No / No** (int4 inference measured at 7.0 GB) | Published numbers only | Literature only | Only third-party CALVIN numbers exist; no checkpoint |
| π0 / π0-FAST / π0.5 (2.9–3.6B) | RT-2 class | Yes (Apache-2.0) | Yes (gemma, LeRobot ports) | **No / No** (inference >8 GB) | — | Not usable | — |
| MiniVLA (~1B, Qwen2.5-0.5B) | RT-2 class, and structurally closest (discrete action tokens) | Yes (MIT) | Yes (MIT; LIBERO and Bridge only) | UNVERIFIED / plausible (est.) | CALVIN only after fine-tuning | Optional proxy **only if** a memory probe passes | No authors' VRAM figure; no CALVIN checkpoint |
| VLA-Adapter-Pro (`VLA-Adapter/CALVIN-ABC-Pro`) | RT-2 class | Yes (MIT) | Yes (MIT), **CALVIN ABC→D** | **No** (README minimum is 8.6 / 9.6 GB) / plausible (est.) | CALVIN ABC→D | **Reference** (ABC→D) | Published 4.50; no D→D checkpoint |
| X-VLA-0.9B (`2toINF/X-VLA-Calvin-ABC_D`) | RT-2 class | Yes (Apache-2.0) | Yes (Apache-2.0), **CALVIN ABC→D** | PEFT plausible, UNVERIFIED / yes (est.) | CALVIN ABC→D | **Reference** (ABC→D) | Pretrained on 290K cross-embodiment episodes |
| RoboVLMs KosMos-PH (`robovlms/RoboVLMs`) | RT-2 class | Yes (licence UNVERIFIED) | Yes (Apache-2.0 on HF), ABC→D and ABCD→D | No / plausible (est.) | CALVIN ABC→D | **Reference** (ABC→D) | 6.8 GB fp32 file close to the RAM limit |
| FLOWER (`mbreuss/flower_calvin_{d,abc,abcd}`) | "Other end-to-end VLA" | Yes (MIT) | Yes (MIT), **D→D, ABC→D, ABCD→D** | UNVERIFIED / **yes (1.85 GB stated)** | CALVIN, both of our splits | **Reference** (both splits) | OXE pretraining. Strongest published D→D score (4.35) |
| Octo-S/B (27M / 93M) | "Other end-to-end" | Yes (MIT, JAX) | Yes (MIT) | Plausible / yes (est.) | CALVIN and RLBench after fine-tuning | Optional direct (not required) | JAX GPU support on WSL2 is "experimental" |

### 1b. Published CALVIN checkpoints (reference baselines)

- **Hier.** means the method is hierarchical (explicit high-level plan or subgoal plus a low-level policy). These are the most relevant comparisons for our hierarchy claim.
- **Avg len** is the published average length over 1000 chains, unless the Key caveat column says otherwise.

| Candidate | Hier.? | Public weights (split) | Fits 6 GB infer? | Eval inputs | Published avg len (D→D / ABC→D) | Proposed role | Key caveat |
|---|---|---|---|---|---|---|---|
| **HULC** | **Yes** (latent plans) | D→D, ABC→D, ABCD→D (Freiburg) | Yes (est.; README says an 8 GB GPU) | static + gripper RGB | 2.64 / 0.67 | **Reference, top priority (hierarchical, both splits)** | The ABC checkpoint (Jul 2022) predates the Sep-2022 ABC dataset bug fix; the effect is UNVERIFIED |
| MCIL (official CALVIN baseline) | **Yes** (latent plans) | D→D (static RGB) | Yes (est.) | static RGB + robot_obs, absolute actions | 0.64 / — | Reference (D→D) | Weak, but it is the official baseline |
| HULC++ | **Yes** (affordance + local policy) | **No CALVIN checkpoint** (real-world only) | — | static + gripper RGB + camera calibration | 3.30 / — | Reference, **published number only** | — |
| SPIL | Partial | D→D, ABC→D (Google Drive) | Yes (est.) | static + gripper RGB | 2.67 / 1.71 | Reference | — |
| GR-MG | **Yes** (goal-image generator + policy) | ABC→D (presumed; UNVERIFIED) | UNVERIFIED (goal generator file 13.75 GB) | static + wrist RGB + proprio | — / 4.04 | Reference if memory allows, otherwise number only | Ego4D + InstructPix2Pix pretraining |
| SuSIE | **Yes** (subgoal images) | ABC→D (HF; no weights licence) | Borderline (est.; JAX) | static RGB | — / 2.69 | Number only | **100 chains**, not 1000 |
| GHIL-Glue | **Yes** | ABC→D (HF; no weights licence) | Borderline (est.; JAX) | static RGB | — / 3.69 | Number only | Likely 100 chains × 4 seeds |
| RoboDual | **Yes** (generalist + specialist) | ABC→D (HF) | **No** (7B) | RGB + depth + gripper | — / 3.66 | Number only | OpenVLA-7B based |
| LCB | **Yes** (LLM + policy) | No code found | — | — | only with enriched instructions (1.78) | Not comparable | Non-standard evaluation |
| GR-1 | No | ABC→D, ABCD→D (ByteDance CDN) | Yes (est.; 195M) | static + gripper RGB + proprio | — / 3.06 | Reference (ABC→D) | Ego4D video pretraining |
| MDT | No | D→D, ABCD→D (Google Drive) | Yes (est.) | static + gripper RGB | 3.72 / — | Reference (D→D) | No ABC→D |
| MoDE | No | D→D, ABC→D, ABCD→D (HF, MIT) | Yes (est.) | static + gripper RGB | *not published* / 4.01 | Reference | OXE pretraining. A D→D checkpoint exists but no number was ever published |
| Seer / Seer-Large | No | ABC→D (Google Drive) | Yes (est.) | static + gripper RGB + proprio | — / 3.98 / 4.28 | Reference (ABC→D) | Pretrained on language-free CALVIN ABC |
| 3D Diffuser Actor | No | ABC→D (HF, MIT) | Yes (est.) | **RGB-D both cams + camera params + proprio** | — / 3.27 (leaderboard), 3.35 (paper v3) | Reference, with caveats | Non-standard step budget; needs depth (sim-rendered at eval) |
| RoboFlamingo | No | ABC→D, ABCD→D (HF; 17.6 GB fp32) | **No** | static + gripper RGB | — / 2.48 | Number only | 3B |
| DeeR-VLA | No | D→D, ABC→D, ABCD→D (HF) | **No** for DeeR-B (paper) | static + gripper RGB | 2.83 / 2.82 | Number only | — |
| RoboUniView | No | D→D (HF, 17.8 GB fp32) | **No** (est.) | RGB + camera params + state | 3.855 / 3.647 | Number only | — |
| UniVLA (OpenDriveLab) | Partial | ABC→D (HF) | **No** (7B) | static RGB | — / 3.80 | Number only | — |
| VPP | Two-stage | ABC→D (HF) | Borderline (est.; 1.5B SVD) | static + wrist RGB | — / 4.33 | Number only | Video pretraining |
| UP-VLA | No | ABC→D (HF, MIT) | Plausible (est.; 1.3B) | UNVERIFIED | — / 4.08 | Number only | — |

### 1c. RLBench reference models

All of them use 3D keyframe control (details in §8).

| Candidate | Public weights | Fits 6 GB (train / infer) | Inputs / action | Published avg (PerAct 18 tasks) | Proposed role | Key caveat |
|---|---|---|---|---|---|---|
| PerAct | Yes (GitHub release, Apache-2.0 code) | No / plausible (est.) | 4 × RGB-D 128², voxels; **keyframe + motion planner** | 42.7 (paper, computed); 49.4 (RVT re-evaluation) | Reference | Different inputs and action space from our executor |
| RVT / RVT-2 | Yes (HF `ankgoyal/rvt`) | No / plausible (est.) | same as PerAct | 62.9 / 81.4 | Reference | **Non-commercial licence** (NVIDIA NC; weights CC-BY-NC-SA) |
| 3D Diffuser Actor | Yes (HF, MIT) | No / plausible (est.) | 4 × RGB-D 256², keypose diffusion + planner | 81.3 | Reference | Needs a quaternion-convention fix |
| 3D-LOTUS | Yes (HF, MIT card) | No (1 A100) / plausible (est.) | point cloud, waypoint + planner | 83.1 | Reference | — |
| SAM2Act | Yes (HF, Apache-2.0) | No / UNVERIFIED | as RVT-2 | 86.8 | Number only | — |
| Act3D | Only 3DDA's reimplementation weights | No / plausible (est.) | 4 × RGB-D, keypose | 65 (own); 63.2 (3DDA) | Number only | — |
| HiveFormer / PolarNet | 10- and 74-task checkpoints only | No / plausible (est.) | 3 × RGB + point cloud, keystep | 18 tasks: 45.3 / 46.4 | Number only | Different RLBench fork and success conditions |

### 1d. ALFRED reference models

- All of these need **ai2thor 2.1.0 and an X display**.
- **(g)** means high-level goal only; **(s)** means goal plus step-by-step instructions.
- VRAM figures are est. No author states inference VRAM.

| Candidate | Hier.? | Public code / weights | Fits 6 GB infer? (est.) | Test-unseen SR | Proposed role | Key caveat |
|---|---|---|---|---|---|---|
| Seq2Seq+PM (official) | No | Yes (MIT) / **yes** (S3, live) | Yes | 0.39 (s) | Reference; retraining it would make it **direct** | torch 1.1 may not run on the Ada GPU (sm_89) |
| E.T. | No | Yes (MIT) / yes (Drive mirror live; INRIA link dead) | Yes | 5.04 (s, human data) / 8.57 (s, +synthetic) | Reference; retraining it would make it **direct** | Frames must be re-rendered with THOR before use |
| MOCA | No (modular perception) | Yes (MIT) / **dead** (S3 403) | — | 7.65 (s) | Number only | — |
| HLSM | **Yes** | Yes (BSD-3) / **Drive folder 404** | — | 20.27 (g) | Number only (unless the checkpoint reappears) | Retraining needs ~600 GB of collected data |
| FILM | **Yes** (modular) | Yes (MIT file) / yes (Drive, 643 MB) | Yes | 24.46 (g) / 26.49 (s) | **Reference (hierarchical)** | Template assumption; learned depth + Mask R-CNN |
| Prompter | **Yes** (FILM fork) | Yes (MIT) / FILM weights + shipped CSV | Yes | 41.53 (g) / 45.32 (s) | Reference (hierarchical) | Paper vs leaderboard numbers differ |
| CAPEAM | **Yes** | Yes (MIT) / FILM + Drive | Yes | 43.69 (g) / 46.11 (s) | Reference (hierarchical) | torch 1.8+cu111 |
| DISCO | **Yes** | Yes (MIT) / yes (Drive, 399 MB) | Yes | 54.7 (g) / 56.5 (s) | **Reference (hierarchical, strongest with live weights)** | torch 1.13 (most likely to run on the Ada GPU) |
| LLM-Planner | **Yes** (LLM + HLSM) | Partial (MIT) / n/a (API) | n/a | 13.41 (g) / 16.42 (s) | Number only | GPT-3 `text-davinci-003` shut down; released e2e agent uses oracle simulator metadata |
| EPA | **Yes** (PDDL) | Not found | — | 36.07 (g) | Number only | — |

---

## 2. RT-1

### 2.1 Official code and weights
- **Repo:** `google-research/robotics_transformer` (TensorFlow, TF-Agents). Apache-2.0, **archived**, last commit 2023-02-11. https://api.github.com/repos/google-research/robotics_transformer
- **What is released:**
  - Model code: FiLM-EfficientNet tokenizer, TokenLearner, transformer and `sequence_agent`.
  - Three TF SavedModel checkpoints, stored via Git LFS: `rt1main`, `rt1multirobot` and `rt1simreal`.
  - There is no training pipeline or data loader. https://raw.githubusercontent.com/google-research/robotics_transformer/HEAD/README.md
- **RT-1-X (Open X-Embodiment):** TF and JAX checkpoints on GCS (`gs://gdm-robotics-open-x-embodiment/open_x_embodiment_and_rt_x_oss/rt_1_x_tf_trained_for_002272480_step.zip`, `.../rt_1_x_jax`). Input is one RGB image plus a task string; output is 7-D gripper actions. https://raw.githubusercontent.com/google-deepmind/open_x_embodiment/HEAD/README.md
- **Additional RT-1 checkpoints** in the same bucket (converged, 15% and begin) are listed by SimplerEnv. https://raw.githubusercontent.com/simpler-env/SimplerEnv/HEAD/README.md
- **Conclusion:** every official checkpoint was trained on Google/OXE robot data, and all are TF/JAX. None was trained on CALVIN or RLBench. They cannot be evaluated fairly on our benchmarks without retraining.

### 2.2 PyTorch reimplementations
None of these ships trained policy weights, and none reports CALVIN or RLBench training. A GitHub search for "rt1 calvin" found 0 repos.

| Repo | Licence | Fidelity | Notes |
|---|---|---|---|
| `maruya24/pytorch_robotics_transformer` | Apache-2.0 | **Highest.** Line-by-line port of the TF FiLM-EfficientNet + TokenLearner + transformer | Deliberately omits `sequence_agent` (training/inference loop). Last push 2023-10. https://raw.githubusercontent.com/maruya24/pytorch_robotics_transformer/HEAD/README.md |
| `Rohan138/rt1-pytorch` | MIT | FiLM-EfficientNet + USE embeddings | Train script for OXE-format data. README: ~38 MB model, **~2.1 GB forward-with-grad per trajectory**. Unfinished TODOs. https://raw.githubusercontent.com/Rohan138/rt1-pytorch/HEAD/README.md |
| `lucidrains/robotic-transformer-pytorch` | MIT | **Low.** Uses a **MaxViT** backbone, not EfficientNet-B3 | Model code only. https://raw.githubusercontent.com/lucidrains/robotic-transformer-pytorch/HEAD/README.md |
| `kyegomez/RT-X` | MIT | Low ("Does not use Efficient Net yet") | https://raw.githubusercontent.com/kyegomez/RT-X/HEAD/README.md |

### 2.3 Architecture facts for a faithful reimplementation
Sources: https://arxiv.org/html/2212.06817, §5.1 and Table 13; official gin config https://raw.githubusercontent.com/google-research/robotics_transformer/HEAD/configs/transformer_mixin.gin
- **Parameters:** 35M in total, running at 3 Hz. **FiLM-EfficientNet-B3** is 16M params (26 MBConv + FiLM layers, ImageNet-pretrained). The transformer is 19M.
- **Image input:** a history of **6 images at 300×300**. Each image gives a 9×9×512 feature map, i.e. 81 tokens.
- **Language conditioning:** instructions are embedded with the **Universal Sentence Encoder**. They condition the network through **FiLM layers initialised to identity** (FiLM weights start at zero).
- **Token reduction:** **TokenLearner** reduces the 81 tokens to **8 per image**, giving 48 tokens in total, plus position encoding.
- **Transformer:** **decoder-only, 8 self-attention layers.** The paper does not state the number of heads. The gin config gives: num_heads 8, layer_size 128, feed_forward_size 512, token_embedding_size 512, vocab_size 256, dropout 0.1, sequence length 6, Adam lr 1e-4.
- **Actions:**
  - **256 uniform bins per action dimension.**
  - 11 dimensions: 7 arm (x, y, z, roll, pitch, yaw, gripper), 3 base and 1 mode.
  - Cross-entropy loss with causal masking. Actions are *not* decoded autoregressively in the final model.
  - Network inference takes 15 ms (Table 13).
- **Implementation choices our reimplementation must document** (our list, not from a source):
  - **Image resolution:** CALVIN gives 200² (static) and 84² (gripper) images, not 300². A second camera is not part of RT-1. We either use the static camera only, or tokenize both cameras (a deviation).
  - **Action space:** 7 action dimensions instead of 11 (no base, no mode), binned at 256 over CALVIN's action bounds.
  - **Language encoder:** USE is a TF-Hub model. Because CALVIN's instruction set is fixed, we can precompute USE embeddings once, offline, on CPU. Replacing USE with another encoder would be a deviation.
  - **Memory:** a crop-size mismatch in the official code (`crop_size` 236 default) is UNVERIFIED against the paper's 300². At 6 GB, batch size will be small. Rohan138's figure of ~2.1 GB per 6-frame trajectory at 300² suggests mixed precision and gradient checkpointing will be needed (est.).

### 2.4 Published third-party RT-1 numbers
Format: success rate for 1..5 tasks in a row, then average length.
- **RoboFlamingo** (arXiv 2311.01378), Table 1. The caption says "We re-implement RT-1"; training used the language-annotated data only. https://arxiv.org/html/2311.01378 (re-checked directly on 2026-09-25)
  - ABCD→D: 0.844 / 0.617 / 0.438 / 0.323 / 0.227, **avg 2.45**
  - ABC→D: 0.533 / 0.222 / 0.094 / 0.038 / 0.013, **avg 0.90**
  - ABCD→D with GPT-4-enriched instructions: avg 0.86
- **GR-1** (arXiv 2312.13139), Table 1, repeats the same rows. It adds "RT-1, 10% data (ABCD→D)" at avg 0.34, and states RT-1 was trained on the ~1% of data that has language annotations. https://arxiv.org/html/2312.13139 (re-checked)
- **Papers that copy these rows:** 3D Diffuser Actor (Table 4), RoboUniView, RoboDual (Table 1), VPP (Table 1), DeeR-VLA (Table 2, which shows "–" for D→D).
- **No published RT-1 result on CALVIN D→D, and none on RLBench.** Searched: LLARVA, HybridVLA, VKT, CIL and others. How RoboFlamingo reimplemented RT-1 (cameras, resolution, encoder) is not stated (UNVERIFIED), and no public RT-1-on-CALVIN code was found.

---

## 3. RT-2 and RT-2-class proxies

### 3.1 RT-2 is not available
- The project page (https://robotics-transformer2.github.io/) links only the paper, the blog and related projects. It has **no code or weights**.
- OpenVLA (https://arxiv.org/html/2406.09246) calls RT-2-X "(55B parameters) ... a state-of-the-art, closed-source VLA".
- RoboFlamingo: "RT-2 ... is not experimentally compared since we have no access to their code, data, and model weights." https://arxiv.org/html/2311.01378
- **RT-2-X was not released.** The Open X-Embodiment README documents only RT-1-X checkpoints (https://raw.githubusercontent.com/google-deepmind/open_x_embodiment/HEAD/README.md). The "RT-2-X API Interest Form" link on https://robotics-transformer-x.github.io/ is commented out in the HTML.

### 3.2 Open models in the same class (VLM backbone fine-tuned to output actions)
Parameter counts come from `safetensors.total` in the HF API unless noted.

| Model | Params | Licence (code / weights) | Action head | 6 GB fine-tune? | 6 GB inference? | CALVIN checkpoint | Published CALVIN | Published RLBench |
|---|---|---|---|---|---|---|---|---|
| OpenVLA `openvla/openvla-7b` | 7.54B | MIT / Llama-2 community | 256-bin tokens | **No.** README: LoRA "at least ~27 GB". Paper Table 1: LoRA 59.7 GB at batch 16 | **No.** Paper Table 2: bf16 16.8, int8 10.2, **int4 7.0 GB** (re-checked) | No (LIBERO only) | ABC→D 3.27 as reproduced by others (UniVLA Tab. A-II, FLOWER Tab. 10); 2.548 (VLM4VLA) | 0.41 on HybridVLA's own 10 tasks (not PerAct-18) |
| OpenVLA-OFT | 7.54B | MIT / Llama-2 | continuous L1, chunks | No (≥25.6 GB) | No (≈16 GB) | No | ABC→D 4.10 (run by the VLA-Adapter authors, Tab. 6) | — |
| MiniVLA `Stanford-ILIAD/minivla-*` | ~1B (blog; `.pt` 5.55 GB) | MIT / MIT | tokens (+ VQ chunks) | UNVERIFIED | plausible (est.) | No | — | — |
| **VLA-Adapter** `VLA-Adapter/CALVIN-ABC-Pro` | 1.25B + 0.44 GB head | MIT / MIT | L1 bridge-attention policy | **No.** README minimum: batch 1 + LoRA 64 = 8.6 GB (orig.) / 9.6 GB (Pro) (re-checked) | plausible (est.) | **Yes, ABC→D** | ABC→D 4.42; Pro **4.50** (Tab. 6; checkpoint log "4.50") | — |
| π0 / π0-FAST / π0.5 (openpi, LeRobot ports) | 3.50B / 2.92B / 3.62B | Apache-2.0 / gemma | flow / FAST tokens | No (LoRA >22.5 GB) | No (>8 GB; 6.7 GB measured on a 4090, FLOWER Tab. 4) | No | π0* 3.509 ABC→D (modified, VLM4VLA) | π0 0.55 (HybridVLA 10 tasks) |
| **RoboVLMs** KosMos-PH | ~1.66B backbone | UNVERIFIED / Apache-2.0 (HF) | LSTM policy head | No | plausible (est.) | **Yes, ABC→D + ABCD→D** (`kosmos_ph_calvin_abc.pt`, 6.82 GB) | ABC→D 4.25, ABCD→D 4.49 | — |
| **X-VLA-0.9B** | 0.88B | Apache-2.0 / Apache-2.0 | flow matching | PEFT plausible (UNVERIFIED) | yes (est.) | **Yes, ABC→D** | ABC→D 4.43 (Tab. 2; per-step values sum to 4.41) | — |
| **FLOWER** | ~1.0B | MIT / MIT | flow matching | UNVERIFIED | **yes, 1.85 GB stated** | **Yes, D→D, ABC→D, ABCD→D** | D→D 4.35, ABC→D 4.53, ABCD→D 4.67 (Tab. 10; HF cards 4.36 / 4.54) | — |
| UniVLA `qwbu/univla-7b-224-sft-calvin` | 7.54B | Apache-2.0 | latent actions | No | No | Yes, ABC→D | ABC→D 3.80 | — |
| **SmolVLA** `lerobot/smolvla_base` | 0.45B | Apache-2.0 / Apache-2.0 | flow-matching expert | plausible at small batch (§4) | yes | No | none published | none published |
| NORA / SpatialVLA / GR00T N1.5 | 3.76B / 4.03B / 2.72B | various (GR00T non-commercial) | — | No | No (SpatialVLA README: 8.5 GB) | No | — | — |

Sources:
- OpenVLA: https://raw.githubusercontent.com/openvla/openvla/HEAD/README.md ; https://arxiv.org/html/2406.09246
- OpenVLA-OFT: https://openvla-oft.github.io/ ; https://arxiv.org/html/2502.19645
- MiniVLA: https://ai.stanford.edu/blog/minivla/
- VLA-Adapter: https://raw.githubusercontent.com/OpenHelix-Team/VLA-Adapter/HEAD/README.md ; https://arxiv.org/html/2509.09372 ; https://huggingface.co/api/models/VLA-Adapter/CALVIN-ABC-Pro
- openpi: https://raw.githubusercontent.com/Physical-Intelligence/openpi/HEAD/README.md
- RoboVLMs: https://huggingface.co/api/models/robovlms/RoboVLMs ; https://arxiv.org/html/2412.14058
- X-VLA: https://huggingface.co/api/models/2toINF/X-VLA-Calvin-ABC_D ; https://arxiv.org/html/2510.10274
- FLOWER: https://huggingface.co/api/models/mbreuss/flower_calvin_d ; https://arxiv.org/html/2509.04996
- UniVLA: https://arxiv.org/html/2505.06111
- VLM4VLA: https://arxiv.org/html/2601.03309v1
- HybridVLA: https://arxiv.org/html/2503.10631

**Takeaways:**
- **No 7B-class VLA fits on 6 GB**, not even for int4 inference (7.0 GB measured).
- **No author states a training footprint below 8.6 GB** for any VLM-based VLA.
- The only RT-2-class model that plausibly trains within 6 GB is **SmolVLA**, with the VLM frozen and a reduced batch size.
- MiniVLA is structurally the closest to RT-2, since it emits discrete action tokens from a VLM, but its memory needs are UNVERIFIED.
- VLA-Adapter, X-VLA, RoboVLMs and FLOWER can serve as **reference** baselines through their released CALVIN checkpoints.

---

## 4. SmolVLA (`lerobot/smolvla_base`)

**Identity and licences**
- 450,046,176 params, Apache-2.0 weights. https://huggingface.co/api/models/lerobot/smolvla_base
- Code: `huggingface/lerobot`, Apache-2.0.
- Backbone: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (Apache-2.0).

**Architecture** (https://arxiv.org/html/2506.01844v1, §3–4)
- SigLIP vision encoder + SmolLM2, using only the first 16 LLM layers.
- 64 visual tokens per frame; no image tiling.
- The state is projected to a single token.
- Flow-matching action expert of about 100M params, producing action chunks of 50. Inference uses 10 flow steps.
- "We train only the action expert module, keeping the VLM frozen."
- Images are resized to 512×512.

**Code defaults** (https://raw.githubusercontent.com/huggingface/lerobot/main/src/lerobot/policies/smolvla/configuration_smolvla.py)
- `chunk_size=50`, `n_obs_steps=1`.
- `max_state_dim=32` and `max_action_dim=32` (zero-padded).
- `resize_imgs_with_padding=(512,512)`.
- `freeze_vision_encoder=True`, `train_expert_only=True`.
- AdamW, lr 1e-4, cosine schedule.
- LoRA/PEFT is supported. https://raw.githubusercontent.com/huggingface/lerobot/main/docs/source/peft_training.mdx
- The base checkpoint expects 3 cameras (256²) and a 6-D state and action. Key renaming and `empty_cameras` adapt this to other setups. https://raw.githubusercontent.com/huggingface/lerobot/main/docs/source/rename_map.mdx

**Memory**
- Official claims: "train on a single consumer GPU". The example uses batch 64 and 20k steps (https://huggingface.co/blog/smolvla), which takes "~4 hrs on a single A100" (https://huggingface.co/docs/lerobot/smolvla).
- Measured in an **unmerged** PR on a 12 GB GPU (https://github.com/huggingface/lerobot/pull/4150):
  - 7.84 GB peak at batch 32 without gradient checkpointing.
  - 2.32 GB with gradient checkpointing.
- **No source measures ≤6 GB.** Our estimate is batch ≈16 without checkpointing, or larger with the PR's checkpointing. Running below the paper's batch 64 is a recipe deviation that must be documented, for example by using gradient accumulation.

**Published results** (paper Table 2)
- LIBERO average 87.3 (Spatial 90 / Object 96 / Goal 92 / Long 71).
- Meta-World average 57.3.
- **No CALVIN or RLBench numbers exist** in the paper, in VLA-Adapter's CALVIN table, or in web searches.

**Data format: LeRobotDataset v3.0**
- `meta/info.json` holds features and fps; `meta/stats.json` holds statistics; `meta/tasks` holds task strings.
- `data/` holds parquet files and `videos/` holds MP4 per camera.
- Feature keys: `observation.images.<cam>`, `observation.state`, `action`, plus a per-frame `task_index`.
- Source: https://raw.githubusercontent.com/huggingface/lerobot/main/docs/source/lerobot-dataset-v3.mdx
- **Third-party CALVIN conversions exist on the HF Hub.** Examples:
  - `fywang/calvin-task-D-D-lerobot`: v2.1, 6,135 episodes, 200² + 84², state 15, action 7.
  - `CollisionCode/calvin_{d_d,abc_d}_lerobot_v2.1`: 5,124 / 17,870 episodes.
  - `dohyun1411/smolvla_calvin_task_D_D_training`: v3.0, but **fps 30**.
- These differ in episode counts, fps and whether the actions are relative or absolute (UNVERIFIED). **For a controlled comparison we should convert our own local copy**, so SmolVLA sees exactly the windows our model sees, rather than use a third-party conversion.

**Evaluation integration**
- LeRobot ships **no CALVIN or RLBench env**. Its `src/lerobot/envs` has libero, metaworld and others.
- The CALVIN env PR #3533 was **closed without merging** (https://github.com/huggingface/lerobot/pull/3533).
- An open issue reports π0 scoring 0 on CALVIN (https://github.com/huggingface/lerobot/issues/1366).
- `allenai/vla-evaluation-harness` (Apache-2.0) marks CALVIN as reproduced and has a LeRobot policy bridge, with SmolVLA marked "integrated, not yet reproduced". https://raw.githubusercontent.com/allenai/vla-evaluation-harness/HEAD/README.md
- **We would write our own wrapper** from CALVIN's official evaluation loop to the SmolVLA policy.

**Proposed role:** **proxy (RT-2 class), controlled**. Label it as "SmolVLA (open VLM-based VLA; RT-2-class proxy), fine-tuned by us".

**Caveat to state:** SmolVLA's recipe (frozen VLM + flow-matching expert, no web co-training) differs from RT-2's (co-fine-tuned 55B VLM, action tokens). The result speaks about *open VLM-based VLAs at our scale*, not about RT-2.

---

## 5. CLIP-RT

**Paper**
- Kang, Kim, Shim, Lee, Zhang (SNU). "CLIP-RT: Learning Language-Conditioned Robotic Policies from Natural Language Supervision", **RSS 2025**, arXiv 2411.00508 (v4). https://arxiv.org/abs/2411.00508 ; https://clip-rt.github.io/

**Idea** (https://arxiv.org/html/2411.00508)
- Contrastive imitation: the model scores image + instruction against text embeddings of **language motion primitives** (e.g. "move arm left by 5cm").
- The best-scoring primitive maps to an end-effector delta, executed via IK.
- 50 base primitives (899 GPT-4 paraphrases). Closed-loop control uses 58 classes.

**Backbone**
- OpenCLIP `ViT-H-14-378-quickgelu`, "986M (≈1B) parameters".
- Runs at 8 Hz on an RTX 3090 in fp32.

**Training data**
- OXE pretraining: ~18.1M transitions. Continuous actions are converted to language by taking the dominant axis.
- Fine-tuning on their own real-robot data: 21K transitions, 18 tasks.
- Real-world results: 53% vs OpenVLA 29% on novel tasks.

**LIBERO**
- The released LIBERO models are **CLIP-RT+**, which adds a 0.3B regression action decoder (1.3B total, L1 loss, chunks of 8×7).
- Scores 95.2 / 99.2 / 94.2 / 83.8, average 93.1 (Table I).
- The **discrete** CLIP-RT on LIBERO (App. F-D, k-means bins per axis) gets only 64.8% on Spatial vs OpenVLA's 84.7, and 74.8% on Object vs 88.4. The authors call this "a limitation".
- **No CALVIN or RLBench results** appear in the paper, on the project page, or in the repo.

**Code**
- https://github.com/clip-rt/clip-rt, **MIT**, last commit 2025-05-13. (`gicheonkang/clip-rt` returns 404.)
- Directories: `pretrain/` (OXE), `finetune/` (real robot), `libero/` (CLIP-RT+ training + eval) and an `open_clip/` fork. https://raw.githubusercontent.com/clip-rt/clip-rt/HEAD/README.md

**Checkpoints** (HF, MIT)
- `clip-rt/clip-rt-oxe-pretrained`: **11.84 GB `.pt`**.
- `clip-rt/clip-rt-finetuned-libero-{10,object,spatial,goal}`: 16.2 GB each, 1.3B params. The card says "Inference: One GPU with 9GB VRAM" (re-checked, https://huggingface.co/clip-rt/clip-rt-finetuned-libero-10/raw/main/README.md).

**Fits 6 GB?**
- **Full fine-tuning of the 986M model does not fit.** Est. ≈16 GB for AdamW states alone.
- CLIP-RT+ inference needs 9 GB as stated.
- Base CLIP-RT inference in fp16 is est. ≈2 GB, so it probably fits.
- LoRA or frozen-tower training of ViT-H at 378 px is **UNVERIFIED** and would need a memory probe.
- **Separate risk:** the 11.84 GB OXE checkpoint (likely including optimizer state; UNVERIFIED) is larger than WSL2's 7.7 GB RAM.
- **Fallback:** a smaller OpenCLIP backbone, ViT-B-32 (151M) or ViT-L-14 (428M), would fit. It would have to be labelled **"CLIP-RT-style (our reimplementation, ViT-B)"**, not CLIP-RT, and it loses the OXE pretraining.

**Mapping CALVIN actions**, three options from the paper:
1. OXE-style dominant-axis binning into the 50–58 language primitives. This is lossy for CALVIN's continuous 7-D relative actions.
2. k-means per axis. The authors show this underperforms.
3. The CLIP-RT+ regression decoder. This bypasses the language-primitive idea.

The choice is a PI decision.

**Other caveat:** OpenCLIP maps the backbone tag to `apple/DFN5B-CLIP-ViT-H-14-378` (licence `apple-amlr`). Whether CLIP-RT's weights inherit that licence is UNVERIFIED.

---

## 6. PaLM-E and "VLM-as-planner" substitutes

- **PaLM-E has no public weights or code.** https://palm-e.github.io/ links only the paper, demo and blog. Its "Code" button is commented out and points to the RT-1 repo. An HF search for "palm-e" returns no official repo. https://huggingface.co/api/models?search=palm-e
- **Gemini Robotics-ER** is API-only (preview). https://ai.google.dev/gemini-api/docs/robotics-overview
- **RoboVQA** released only data and eval code, no model. https://raw.githubusercontent.com/google-deepmind/robovqa/HEAD/README.md
- **Open-weight VLMs that could play the high-level-planner role** (these are candidates only, not recommendations). Params come from the HF API. "Fits 6 GB 4-bit" is est.:

| HF id | Params | Licence | 6 GB (est.) |
|---|---|---|---|
| HuggingFaceTB/SmolVLM-256M / 500M-Instruct | 0.26B / 0.51B | Apache-2.0 | yes (fp16 too) |
| HuggingFaceTB/SmolVLM2-2.2B-Instruct | 2.25B | Apache-2.0 | yes (4-bit) |
| OpenGVLab/InternVL2_5-1B / -2B, InternVL3-1B / -2B | 0.94B / 2.2B | MIT (InternVL3: Apache tag; Qwen component) | yes |
| Qwen/Qwen2-VL-2B-Instruct, Qwen/Qwen3-VL-2B-Instruct | 2.2B / 2.1B | Apache-2.0 | yes |
| Qwen/Qwen2.5-VL-3B-Instruct | 3.75B | **Qwen research licence (non-commercial)** | likely |
| google/paligemma(2)-3b-pt-224 | 2.9–3.0B | Gemma, gated | yes |
| nvidia/Cosmos-Reason2-2B (card mentions robot planning) | 2.44B | NVIDIA Open Model License, gated | yes |
| BAAI/RoboBrain2.0-3B (card claims long-horizon planning) | 3.75B | Apache-2.0 tag (vs Qwen2.5-VL base licence: UNVERIFIED) | likely |
| microsoft/Florence-2-base / -large | 0.23B / 0.78B | MIT | yes. A weak fit, since it is not a chat or planning model |
| EmbodiedGPT, LEO, RoboBrain 1.0 (8B), Magma-8B, Cosmos-Reason1-7B | ≥7B | various | no |

Sources: https://huggingface.co/api/models/<id> for each row; https://huggingface.co/BAAI/RoboBrain2.0-3B ; https://huggingface.co/nvidia/Cosmos-Reason2-2B

**Note for the PI:**
- A "PaLM-E-style proxy" (an open small VLM emitting language subgoals to a low-level policy) is structurally the same as our own planner–executor. It is therefore better framed as a **planner-backbone ablation** than as an external baseline.
- If it is used, it must be labelled "PaLM-E-style proxy (VLM X + our executor)", never PaLM-E.
- Published hierarchical references (HULC, HULC++, GR-MG, SuSIE and others) already cover the "hierarchical baseline" role on CALVIN.

---

## 7. Published CALVIN checkpoints: details

**Common facts**
- The CALVIN leaderboard, with an "Input" column per row, is at http://calvin.cs.uni-freiburg.de/ ; the README "SOTA Models" section points there (https://raw.githubusercontent.com/mees/calvin/HEAD/README.md).
- Our eval budget per 1000-chain run is ~3–10 h (`docs/BENCHMARK_FEASIBILITY.md` §2). Most reference models therefore need to be "numbers only" unless the PI picks a short list.
- Each model needs its own environment. HULC and MCIL use py3.8 / torch 1.13 / PL 1.8.6, which is close to our `calvin` env. MDT, MoDE and FLOWER use py3.8–3.9 / torch 2.x. SuSIE and GHIL-Glue use JAX; JAX GPU on WSL2 is "experimental" (https://docs.jax.dev/en/latest/installation.html).

### 7.1 Hierarchical CALVIN methods (most relevant to our claim)

- **MCIL / CALVIN baseline** (arXiv 2112.03227)
  - Checkpoint: http://calvin.cs.uni-freiburg.de/model_weights/D_D_static_rgb_baseline.zip (HTTP 200, 673 MB). Its embedded config: `rgb_static` only, `robot_obs`, **absolute actions**, PlanProposal and PlanRecognition networks.
  - D→D static RGB: 48.9 / 12.9 / 2.6 / 0.5 / 0.08 → **0.64**.
  - Other published rows: "+delta actions" 1.82; ABC→D 0.31; ABCD→D 0.40.
  - Sources: https://arxiv.org/html/2112.03227, the leaderboard. Code licence MIT.
- **HULC** (arXiv 2204.06252; lukashermann/hulc, MIT)
  - Checkpoints: `http://hulc.cs.uni-freiburg.de/model_weights/HULC_{D_D,ABC_D,ABCD_D}.zip`. D_D was re-checked: HTTP 200, 486.8 MB, Last-Modified 2023-02-24.
  - Inputs: static + gripper RGB, `rel_actions`, MiniLM language embeddings.
  - 47.1M trainable params. README: evaluation "requires a single NVIDIA GPU with 8GB" (est. fits 6 GB, since weights are <0.3 GB).
  - Numbers:
    - D→D: 82.7 / 64.9 / 50.4 / 38.5 / 28.3 → **2.64**
    - ABC→D: 41.8 / 16.5 / 5.7 / 1.9 / 1.1 → **0.67**
    - ABCD→D: **3.06**
  - Caveat: the ABC/ABCD zips are dated Jul 2022, before the README's "16 Sep 2022 MAJOR BUG in ABC/ABCD dataset" fix. The effect is UNVERIFIED; re-evaluating on the fixed data is advisable.
  - Sources: https://raw.githubusercontent.com/lukashermann/hulc/HEAD/checkpoints/download_model_weights.sh ; https://arxiv.org/html/2204.06252
- **HULC++** (arXiv 2210.01911; mees/hulc2, MIT)
  - **No CALVIN checkpoint.** Only `real_world_checkpoints.zip` exists.
  - High level: affordance model on static RGB, which estimates depth and needs camera calibration. Low level: model-based reaching, then a learned local policy.
  - D→D (Table I, 3 seeds): "Ours + R3M" 93 / 79 / 64 / 52 / 40 → **3.30**.
  - Sources: https://raw.githubusercontent.com/mees/hulc2/HEAD/README.md ; https://arxiv.org/html/2210.01911
- **SPIL** (arXiv 2305.19075; hk-zh/spil, MIT)
  - Checkpoints: Google Drive, D→D and ABC→D.
  - D→D 2.67; ABC→D 1.71 (Table I).
  - Builds on HULC with a frozen base-skill prior. How much of the hierarchy it keeps is UNVERIFIED.
  - Sources: https://raw.githubusercontent.com/hk-zh/spil/HEAD/README.md ; https://arxiv.org/html/2305.19075
- **GR-MG** (arXiv 2408.14368; bytedance/GR-MG, Apache-2.0)
  - Checkpoints (ByteDance CDN, both HTTP 200): policy `epoch=47-step=83712.ckpt` (1.28 GB) and `goal_gen.ckpt` (13.75 GB). The split is unlabelled; ABC→D is presumed (UNVERIFIED).
  - Architecture: InstructPix2Pix goal-image generator + GR-1-style policy. Inputs: static + wrist RGB + proprio.
  - ABC→D: 96.8 / 89.3 / 81.5 / 72.7 / 64.4 → **4.04** (Table I).
  - VRAM: UNVERIFIED. The 13.75 GB checkpoint file also exceeds WSL2's RAM (it may include optimizer state).
  - Sources: https://raw.githubusercontent.com/bytedance/GR-MG/HEAD/README.md ; https://arxiv.org/html/2408.14368
- **SuSIE** (arXiv 2310.10639)
  - Checkpoint: HF `patreya/susie-calvin-checkpoints` (diffusion 3.44 GB + policy 369 MB). **No weights licence.** JAX.
  - ABC→D: 87 / 69 / 49 / 38 / 26 → 2.69, **averaged over 100 chains** (not 1000).
  - Source: https://arxiv.org/html/2310.10639
- **GHIL-Glue** (arXiv 2410.20018)
  - Checkpoint: HF `kyle-hatch-tri/ghil-glue-checkpoints` (no weights licence).
  - ABC→D **3.69** (Table I, 4 seeds). The eval script sets `NUM_EVAL_SEQUENCES=100`.
- **RoboDual** (arXiv 2410.08001)
  - Checkpoints: HF `qwbu/RoboDual-*`.
  - An OpenVLA-7B generalist conditions a 20M specialist. ABC→D **3.66**. Eval uses sim depth.
  - **Does not fit 6 GB.**
- **LCB** (arXiv 2405.04798)
  - An LLM `<ACT>` token conditions the policy. No code was found (https://fredshentu.github.io/LCB_site/).
  - Its only result is ABC→D with GPT-4-enriched instructions (1.78), so it is **not comparable**.

### 7.2 Flat (non-hierarchical) CALVIN checkpoints
- **GR-1** (arXiv 2312.13139; bytedance/GR-1, Apache-2.0)
  - Checkpoints: `snapshot_ABC.pt` and `snapshot_ABCD.pt` (197 MB each; ByteDance CDN, live).
  - 195M params (46M trainable). Inputs: static + gripper RGB + proprio.
  - ABC→D 85.4 / 71.2 / 59.6 / 49.7 / 40.1 → **3.06**; ABCD→D **4.21** (Table 1, re-checked).
  - Ego4D video pretraining. No D→D.
  - Sources: https://raw.githubusercontent.com/bytedance/GR-1/HEAD/README.md ; https://arxiv.org/html/2312.13139
  - GR-1-format LMDB data plus GR-1 checkpoints are also at HF `StarCycle/calvin_lmdb` (see the feasibility report).
- **MDT** (arXiv 2407.05996; MIT)
  - Checkpoints: Google Drive (https://drive.google.com/drive/folders/13EDBcdYyOV7FsF9Z7Eb0YN8aMTrtsAsi), **D→D and ABCD→D only**.
  - MDT-V D→D 93.7 / 84.5 / 74.1 / 64.4 / 55.6 → **3.72**; ABCD→D 4.52.
  - 40–75M trainable params, plus frozen CLIP.
  - Source: https://arxiv.org/html/2407.05996
- **MoDE** (arXiv 2412.12953; MIT)
  - Checkpoints: HF `mbreuss/MoDE_CALVIN_{D,ABC_1,ABC_2,ABC_3,ABCD}` (re-checked, MIT; `model_cleaned.safetensors` 3.3 GB).
  - ABC→D **4.01**; ABCD→D 4.39. **No published D→D number.**
  - 436M active params. OXE pretraining.
  - Source: https://arxiv.org/html/2412.12953
- **FLOWER** (arXiv 2509.04996; MIT)
  - Checkpoints: HF `mbreuss/flower_calvin_{d,abc,abcd}` (re-checked: ~1.0B params, MIT; the D card shows 98.4 / 94.0 / 87.9 / 81.7 / 74.1 → 4.36).
  - Paper Table 10: D→D **4.35**, ABC→D **4.53**, ABCD→D 4.67.
  - "Only requires 1.85 GB of VRAM". Inputs: static + gripper RGB.
  - OXE pretraining.
  - Source: https://huggingface.co/mbreuss/flower_calvin_d
- **Seer / Seer-Large** (arXiv 2412.15109; Apache-2.0)
  - Checkpoints: Google Drive, ABC→D.
  - **3.98** / **4.28** (Table 2).
  - 316M / 0.57B params. Pretrained on language-free CALVIN ABC.
  - Source: https://raw.githubusercontent.com/InternRobotics/Seer/HEAD/README.md
- **3D Diffuser Actor** (arXiv 2402.10885; MIT)
  - Checkpoint: HF `katefgroup/3d_diffuser_actor` (`diffuser_actor_calvin.pth`), ABC→D.
  - Inputs: **RGB-D point clouds from both cameras + camera params + proprio.** At eval the sim can render depth; retraining would need depth, which our local copy lacks.
  - ABC→D **3.27** (leaderboard) / **3.35** (paper v3 Table 4).
  - Protocol deviation: "a maximum temporal horizon of 60 trajectories for each task" (keyposes) instead of 360 steps.
- **VLA-Adapter-Pro, X-VLA, RoboVLMs:** see §3.2. All are ABC→D only: 4.50, 4.43, 4.25.
- **Numbers only**, because they do not fit 6 GB or have other issues:
  - RoboFlamingo: ABC→D 2.48, ABCD→D 4.09. 3B, 17.6 GB fp32 `.pth`. https://arxiv.org/html/2311.01378
  - DeeR-VLA: D→D 2.83, ABC→D 2.82. The paper says DeeR-B needs all 12 LLM layers at ~0.5 GB each, plus the vision encoder. https://arxiv.org/html/2411.02359
  - RoboUniView: D→D 3.855, ABC→D 3.647. ~3B fp32. https://arxiv.org/html/2406.18977
  - UniVLA: 3.80 (7B).
  - VPP: 4.33 (1.5B SVD; borderline). https://arxiv.org/html/2412.14803
  - UP-VLA: ABC→D 4.08. https://arxiv.org/html/2501.18867
  - DreamVLA: 4.44. Whether its HF checkpoint is the CALVIN one is UNVERIFIED.
- **Not investigated** (found via the HF search `api/models?search=calvin`): Xiaomi-Robotics-0-Calvin, UD-VLA, avavla-calvin-abc2d, StarVLA uploads, hifvla-calvin-abc, GreenVLA-calvin, RLinf-OpenVLAOFT-CALVIN-SFT, AIDA-Pi0-CALVIN-ABC-SFT, `hywslxh/calvin_abc_flamingo_3b_ift`.

**D→D coverage.** Released checkpoints with a published D→D score are HULC, MCIL, SPIL, MDT, FLOWER, DeeR and RoboUniView. MoDE has a D→D checkpoint but no published score. Of these, **HULC, MCIL and SPIL are hierarchical**. HULC, MCIL, SPIL, MDT, FLOWER and MoDE fit 6 GB (est., except FLOWER, which is stated).

---

## 8. RLBench reference models: details

**Key fact:** every standard RLBench reference with public weights is a **3D keyframe method**.
- It takes 3–4 calibrated **RGB-D** cameras and predicts the next keyframe: a 6-DoF end-effector pose, gripper state and collision flag.
- RLBench's sampling-based motion planner then reaches that pose, with at most ~25 keyframes per episode.
- This differs from our executor (image + subgoal → per-step actions) in inputs, action space and control rate. **Any comparison is a reference comparison across control regimes, and must be labelled as such.**

- **PerAct** (arXiv 2209.05451; peract/peract, Apache-2.0 code)
  - Checkpoint: `peract_600k.zip`, a GitHub release (18 tasks, 100 demos per task, final and not best checkpoint).
  - Inputs: 4 RGB-D cameras at 128², a 100³ voxel grid, 4-D proprio.
  - Training: 8 V100 × 16 days.
  - Paper average (computed from Table 1, 25 episodes per task): 42.7. RVT's re-evaluation of the released checkpoint: **49.4** (re-checked, https://arxiv.org/html/2306.14896).
  - Needs the `MohitShridhar/RLBench` and YARR `peract` branches, py3.8.
  - Source: https://raw.githubusercontent.com/peract/peract/HEAD/README.md
- **RVT / RVT-2** (NVlabs/RVT)
  - Checkpoints: HF `ankgoyal/rvt` (`rvt/model_14.pth` 436 MB; `rvt2/model_99.pth` 868 MB).
  - Scores: RVT **62.9** (Table 1), RVT-2 **81.4** (Table I).
  - Training: 8 V100.
  - **Licence:** code NVIDIA Source Code License (non-commercial); weights CC-BY-NC-SA-4.0.
  - Sources: https://raw.githubusercontent.com/NVlabs/RVT/HEAD/README.md ; https://arxiv.org/html/2406.08545
- **3D Diffuser Actor**
  - Checkpoint: HF `katefgroup/3d_diffuser_actor` (`diffuser_actor_peract.pth`, MIT).
  - Scores: 18 tasks, multi-view **81.3**; GNFactor 10-task single-view 78.4.
  - Weights use wxyz quaternions, while RLBench uses xyzw.
  - Source: https://arxiv.org/html/2402.10885
- **3D-LOTUS**
  - Checkpoint: HF `rjgpinel/3dlotus` (MIT card).
  - Score: RLBench-18 **83.1**.
  - Training: 1 A100, about 11–14 h. The cheapest to retrain.
  - Source: https://arxiv.org/html/2410.01345
  - **3D-LOTUS++** adds an LLM task planner (hierarchical) and is evaluated on GemBench.
- **SAM2Act**
  - Checkpoint: HF `hqfang/sam2act-models`.
  - Score: **86.8**.
  - Training: 32 GPUs.
  - Source: https://arxiv.org/html/2501.18564
- **Act3D**
  - Checkpoint: only the 3DDA authors' re-implementation weights (`act3d_peract.pth`).
  - Scores: 65 (own); 63.2 (3DDA retrain).
  - The repo has no licence.
  - Source: https://arxiv.org/html/2306.17817
- **HiveFormer and PolarNet** (vlc-robot)
  - Checkpoints: 10-task and 74-task only.
  - Their RLBench fork (`rjgpinel`) differs in success conditions and 3D models from the PerAct fork, and they evaluate 500 episodes per task.
  - 18-task scores: 45.3 (HiveFormer, PolarNet's re-implementation) / 46.4 (PolarNet).
  - Source: https://arxiv.org/html/2309.15596
- **2D-image or dense-control numbers on RLBench (non-standard task sets):**
  - LLARVA: 7B, 12 of the 18 tasks, 43.3 vs PerAct 55.3. https://arxiv.org/html/2406.11815
  - HybridVLA's own 10 tasks: OpenVLA 0.41, π0 0.55. https://arxiv.org/html/2503.10631
  - HDP (Hierarchical Diffusion Policy, hierarchical): 80.18 on 11 tasks; ACT 18.36 and Diffusion Policy 15.18 in the same table. Only the low-level code is released. https://arxiv.org/html/2403.03890
  - **No RT-1 RLBench number exists.**
- **Fidelity notes:**
  - Use each checkpoint's own evaluation code and its RLBench fork.
  - The PerAct README warns that locally regenerated demos give different scenes than the pre-generated test split. Reference evaluations should use the pre-generated test episodes (e.g. HF `rjgpinel/RLBench-18Task`, 5.8 GB, per the feasibility report).
  - Our CPU-only (llvmpipe) rendering of 4 RGB-D cameras will make reference evaluation slow (est.).
- **VRAM:** no source states inference VRAM for any of these. Checkpoints are 0.12–0.87 GB, so batch-1 inference is plausible (est.). Retraining at paper settings is infeasible for all of them.

---

## 9. ALFRED reference models

### 9.1 Benchmark facts relevant to baselines

**Data** (https://raw.githubusercontent.com/askforalfred/alfred/HEAD/data/README.md; S3 links HEAD-checked)
- Lite `json_2.1.0.7z`: 35 MB.
- `json_feat_2.1.0.7z`: 17.8 GB.
- `full_2.1.0.7z`: 116 GB.
- Extraction needs about double the space.
- `download_data.sh` uses `sudo apt-get install p7zip-full`, so we need a user-space 7z.

**Splits** (Prompter §V, https://arxiv.org/pdf/2211.03267)
- Train 21,023; valid seen 820 / unseen 821; test seen 1,533 / unseen 1,529.

**Requirements**
- Official requirements: torch==1.1.0, ai2thor==2.1.0. README hardware: GTX 1080 Ti 12 GB. https://raw.githubusercontent.com/askforalfred/alfred/HEAD/requirements.txt
- The 2.1.0 Unity build (`thor-201909061227-Linux64.zip`) is still downloadable.

**Leaderboard**
- README: "As of April 2025, the Ai2 leaderboard has been deprecated" (re-checked).
- Test-set results are now submitted **by email** (askforalfred@googlegroups.com): one submission per 7 days, `max_steps=1000`, `max_fails=10`.
- Test-time input must be RGB + language only. No simulator depth, masks or metadata; learned depth and segmentation are allowed.
- The askforalfred.com leaderboard table has entries dated as late as 2026-09-21, which suggests submissions are still processed. https://askforalfred.com/leaderboard/leaderboard.html
- leaderboard.allenai.org did not respond. EvalAI was not checked (UNVERIFIED).

**X server**
- ALFRED's `scripts/startx.py` requires sudo and an NVIDIA Xorg driver (raises "no nvidia cards found" otherwise). https://raw.githubusercontent.com/askforalfred/alfred/HEAD/scripts/startx.py
- It very likely will not work under WSL2 (inference, untested).
- The WSLg display worked for AI2-THOR 5.0 (`docs/BENCHMARK_FEASIBILITY.md` §4). Whether it hosts ai2thor 2.1.0 is UNVERIFIED.

**GPU architecture risk**
- The RTX 4050 is Ada (sm_89). NVIDIA: CUDA 11.8 is the first toolkit with native sm_89 support; older builds only work if they carry compatible cubin or PTX. https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html
- So the old torch builds these baselines pin (1.1 ALFRED, 1.5 MOCA, 1.6/cu102 HLSM and FILM, 1.7.1 E.T.) **may not run on our GPU**. UNVERIFIED; test before relying on them.
- DISCO (torch 1.13) and CAPEAM (1.8+cu111) are the most likely to run (inference).

**Reporting rule:** report the language setting with every number, goal-only (g) or goal plus step-by-step (s). Also note that FILM, Prompter, CAPEAM and DISCO rely on a 7-task-type template assumption.

### 9.2 Per-model facts
SR / GC in %, PLW in parentheses where given.

- **Seq2Seq / Seq2Seq+PM** (arXiv 1912.01734; askforalfred/alfred, MIT)
  - Checkpoint: `seq2seq_pm_chkpt.zip` (1.5 GB, HTTP 200, re-checked).
  - Inputs: frozen ResNet-18 + LSTM, predicting actions and masks; no extra models.
  - Table 3, Seq2Seq+PM (s): valid seen 3.7 / 10.0; valid unseen 0.0 / 6.9; test seen 4.0 / 9.4; **test unseen 0.4 / 7.0**.
  - The README warns some users had to retrain to reproduce the numbers.
  - Sources: https://arxiv.org/pdf/1912.01734 ; https://raw.githubusercontent.com/askforalfred/alfred/HEAD/models/README.md
- **E.T.** (arXiv 2105.06453; alexpashevich/E.T., MIT)
  - Checkpoints: INRIA link timed out; Google Drive mirror live (776 MB).
  - Dependencies: py3.7, torch 1.7.1. Extra models: Faster R-CNN + Mask R-CNN.
  - Table 8 (s):
    - Human data only: valid unseen 3.17, **test unseen 5.04**.
    - With synthetic pretraining: valid unseen 7.32, test unseen 8.57.
  - Sources: https://raw.githubusercontent.com/alexpashevich/E.T./HEAD/README.md ; https://arxiv.org/abs/2105.06453
- **MOCA** (arXiv 2012.03208; gistvision/moca, MIT)
  - Checkpoints: **dead** (S3 returns 403, re-checked).
  - Table 1 (s): valid unseen 5.36, test unseen 7.65.
- **HLSM** (arXiv 2107.05612; valtsblukis/hlsm, BSD-3), **hierarchical** (high-level subgoal policy + low-level controllers)
  - Checkpoints: the Drive folder returns 404.
  - Retraining needs a data collection of about 600 GB.
  - Table 1 (g): valid unseen 18.28 / 31.24; test unseen **20.27** / 30.31.
  - Source: https://arxiv.org/abs/2107.05612
- **FILM** (arXiv 2110.07342; soyeonm/FILM, MIT LICENSE file), **hierarchical / modular** (language → subtask template → semantic map + search policy)
  - Checkpoints: live (Drive, 643 MB). Language outputs are precomputed in the repo.
  - Dependencies and inputs: py3.6, torch 1.6; Mask R-CNN + learned depth from RGB.
  - Test unseen: 24.46 (g) / 26.49 (s). Valid unseen: 20.10 (g) / 20.61 (s). A newer seed reaches 27.80 (README).
  - Source: https://arxiv.org/abs/2110.07342
- **Prompter** (arXiv 2211.03267; `hitachi-rd-cv/prompter-alfred`, MIT; the `hitachi-nlp` URL returns 404), **hierarchical**, FILM fork
  - Test unseen: 41.53 (g) / 45.32 (s). Valid unseen (g): 50.18.
  - Its leaderboard entry (45.72) differs from the paper's number.
- **CAPEAM** (arXiv 2308.07241; snumprlab/capeam, MIT), **hierarchical**
  - Test unseen: 43.69 (g) / 46.11 (s).
- **DISCO** (arXiv 2407.14758; AllenXuuu/DISCO, MIT), **hierarchical**
  - Checkpoints: live (Drive, 399 MB). Environment: py3.8, torch 1.13.
  - Extra models: Mask R-CNN + depth and affordance U-Nets.
  - Test unseen: **54.7** (g) / 56.5 (s). Valid unseen: 55.0 (g) / 59.1 (s).
- **LLM-Planner** (arXiv 2212.04088; OSU-NLP-Group/LLM-Planner, MIT), **hierarchical** (LLM plan + HLSM)
  - The paper used `text-davinci-003`, which OpenAI shut down on 2024-01-04. https://developers.openai.com/api/docs/deprecations
  - The released `e2e/` agent defaults to gpt-4o-mini and reads simulator `metadata['objects']`, i.e. oracle grounding. That violates the leaderboard rules and is not comparable.
  - Test unseen (paper): 13.41 (g) / 16.42 (s).
  - It also needs a paid closed API, so it is **not usable**. Cite numbers only.
- **EPA** (arXiv 2306.01295), neural-symbolic, **hierarchical**
  - No code found.
  - Test unseen (g): 36.07.

---

## 10. Recommendation for PI

These are proposals only. Nothing is final until the PI approves.

### 10.1 CALVIN (D→D and ABC→D, our language-annotated windows, standard 1000 chains)

- **Direct:**
  - **RT-1 (our reimplementation)**
    - PyTorch, following §2.3 exactly (FiLM-EfficientNet-B3, TokenLearner 8 tokens, 6-frame history, 8-layer decoder, 256-bin action tokens, USE embeddings precomputed offline).
    - Trained on exactly our data and evaluated with our protocol.
    - Starting point: `maruya24/pytorch_robotics_transformer` (Apache-2.0).
    - Sanity check: ABC→D should land in the range of the published reimplementation (0.90, RoboFlamingo). There is no published D→D figure.
    - Label: "RT-1 (reimplemented, trained on our CALVIN data)".
- **Proxy (controlled):**
  - **SmolVLA** fine-tuned by us on our data (converted to LeRobot v3.0 from our own local copy), as the **RT-2-class proxy**.
    - Requires a short memory probe on the 4050 first. Batch size and gradient accumulation must be documented as a deviation from batch 64.
  - **CLIP-RT:**
    - (a) The released `clip-rt-oxe-pretrained` 1B model with LoRA or frozen-tower fine-tuning, **only if** a memory probe fits 6 GB and the 11.8 GB checkpoint can be loaded within RAM.
    - Otherwise, (b) a **"CLIP-RT-style" reimplementation** with a smaller OpenCLIP backbone, labelled as such.
    - The PI also needs to choose the action mapping: language-primitive classes (faithful to the paper, lossy) or the CLIP-RT+ regression decoder.
  - **Optional:** MiniVLA (structurally closest to RT-2: action tokens from a small VLM), only if a memory probe shows LoRA fits.
- **Reference (evaluated by us with the 1000-chain protocol).** Proposed short list, subject to compute:
  - **HULC**, D→D + ABC→D (hierarchical; fits; closest to our hierarchy claim).
  - **FLOWER**, D→D + ABC→D (strongest open checkpoint on both splits; 1.85 GB).
  - **MDT**, D→D.
  - **GR-1**, ABC→D (which also reports RT-1 in the same table).
  - Optionally **VLA-Adapter-Pro**, **X-VLA** or **RoboVLMs**, ABC→D, as open VLM-based references.
  - **MCIL**, D→D (hierarchical official baseline; cheap).
  - At roughly 3–10 h per 1000-chain run, 6–8 runs cost roughly 1–3 days of machine time.
- **Reference (published numbers only, cited with source and any protocol difference):** HULC++, SPIL, GR-MG, SuSIE and GHIL-Glue (100 chains), RoboDual, MoDE, Seer, 3D Diffuser Actor (different step budget, needs depth), RoboFlamingo, DeeR, RoboUniView, UniVLA, VPP, OpenVLA / OpenVLA-OFT / π0 (third-party reproductions).

### 10.2 RLBench
- **Direct:** RT-1 (our reimplementation), plus SmolVLA and CLIP-RT(-style) as proxies, trained on our locally generated demos with the same cameras, action space and evaluation protocol as our model. These are the only controlled RLBench comparisons.
- **Reference:**
  - Cite PerAct (49.4 re-evaluation), RVT (62.9), RVT-2 (81.4), 3D Diffuser Actor (81.3), 3D-LOTUS (83.1) and SAM2Act (86.8) on the **PerAct 18-task** set, clearly labelled "3D keyframe + motion planner, 4× RGB-D".
  - If we want to evaluate one ourselves, PerAct (Apache-2.0) or 3DDA (MIT) are the licence-clean options. Use their own eval code and the pre-generated test episodes.
  - For comparability, the PI may want our RLBench task list to be a subset of the PerAct 18 tasks (PI decision).
- **No published RT-1 or SmolVLA RLBench numbers exist.**

### 10.3 ALFRED
- **ALFRED's action space rules out off-the-shelf VLA baselines.** Actions are discrete navigation plus interactions that need an **object mask**. RT-1, SmolVLA and CLIP-RT would all need a new discrete-action + mask head, which makes them substantially different models. We therefore do **not** propose RT-1, SmolVLA or CLIP-RT as ALFRED baselines unless the PI wants that adaptation. If it is made, it must be labelled, e.g. "RT-1-style token policy adapted to ALFRED".
- **Direct (proposed):** retrain the **official Seq2Seq+PM** and/or **E.T. (human data only, no synthetic data)** on the ALFRED train split with our protocol.
  - Both are flat, end-to-end baselines trained only on ALFRED data.
  - Feasibility depends on the old torch versions running on sm_89, or on porting to a newer torch (a documented change).
- **Reference (hierarchical, live checkpoints):** **DISCO** (strongest; torch 1.13), **FILM**, and optionally Prompter / CAPEAM (FILM-based).
  - Evaluate them on valid-seen / valid-unseen with their own code.
  - Test-set numbers only via the email leaderboard, one submission per 7 days.
  - Always report the language setting, (g) or (s).
- **Numbers only:** HLSM (checkpoint unreachable), MOCA (checkpoint dead), LLM-Planner (closed, retired API; oracle-metadata e2e agent), EPA (no code).
- **Blockers to test first** (existing decision D6):
  - ai2thor 2.1.0 on the WSLg display. **RESOLVED after this report was written:** THOR 2.1.0
    runs on the WSLg X server with GPU GL, and `startx.py`/sudo is not needed. 16/16 official
    expert replays satisfy ALFRED's goal checker (RESEARCH_LOG Entry 9,
    `feasibility/alfred/replay_expert.log`).
  - Old torch builds on the Ada GPU (still to be tested).
  - Disk: 17.8 GB for `json_feat_2.1.0`, or 116 GB for the full data.
- **The scripted AI2-THOR 5.0 suite has no external baselines.** Only the direct baselines trained by us apply there, and results are reported separately from ALFRED (decision D6).

### 10.4 What cannot be claimed
- **No comparison with RT-2, RT-2-X or PaLM-E.** Their weights are not public. Say "RT-2-class proxy (SmolVLA)" or "PaLM-E-style proxy (open VLM + executor)", never "RT-2" or "PaLM-E".
- **RT-1 numbers are for our reimplementation**, trained on CALVIN or RLBench data at small scale. They are not Google's RT-1 (different data, 130k episodes vs ours, and different input resolution).
- **Reference checkpoints are not controlled comparisons.** They use extra pretraining (GR-1: Ego4D; FLOWER, MoDE, X-VLA: OXE / cross-embodiment; Seer: CALVIN language-free data; GR-MG and SuSIE: InstructPix2Pix) or different inputs (3DDA: depth + camera params).
- **Numbers from other protocols are not directly comparable to 1000-chain results:** SuSIE and GHIL-Glue (100 chains), 3DDA (keypose step budget), LCB (enriched instructions).
- **RLBench keyframe methods are not like-for-like** with a per-step image-conditioned executor.
- **Quantized or offloaded evaluation of a large model** (e.g. OpenVLA int4) would not be the published model. OpenVLA does not fit even in int4.
- **200-chain CALVIN runs** are labelled partial (decision D7) and are not compared against 1000-chain published numbers.

### 10.5 Decisions needed from the PI
1. Approve the direct and proxy set: RT-1 reimplementation, SmolVLA and CLIP-RT(-style). Also decide whether to add MiniVLA.
2. Approve short memory probes (no training runs) for SmolVLA, CLIP-RT-1B (LoRA / frozen) and MiniVLA on the 4050.
3. For CLIP-RT: choose the action mapping (language primitives vs CLIP-RT+ regression decoder). If the 1B model does not fit, approve the "CLIP-RT-style" smaller backbone.
4. Choose the CALVIN reference short list to evaluate ourselves (compute budget) vs cite only.
5. Choose the RLBench task set: PerAct-18 subset vs our own.
6. Decide on a "PaLM-E-style" planner proxy. Recommended framing: a planner-backbone ablation, not an external baseline.
7. ALFRED:
   - Approve retrained Seq2Seq+PM and/or E.T. (human data only) as direct baselines.
   - Approve DISCO and FILM as hierarchical references.
   - Decide whether a VLA-style baseline adapted to ALFRED's discrete action + mask interface is wanted at all.

---

## 11. Items we could not verify (consolidated)

- **6 GB memory:** no source measures SmolVLA, CLIP-RT, MiniVLA or X-VLA training at ≤6 GB. The only stated inference VRAM figures are FLOWER 1.85 GB, OpenVLA 7.0 GB (int4) and the CLIP-RT+ LIBERO checkpoints 9 GB. Everything else marked "est." is arithmetic.
- **RT-1 reimplementation:** how RoboFlamingo and GR-1 reimplemented RT-1 on CALVIN (cameras, resolution, text encoder). The official code's crop size (236) vs the paper's 300².
- **CALVIN checkpoints:**
  - Whether the HULC ABC/ABCD checkpoints are affected by the Sep-2022 dataset bug.
  - Whether the GR-MG checkpoint is ABC→D, and its VRAM.
  - The MoDE D→D score (no published number).
  - Which RoboDual specialist variant produced 3.66, and the chain count of DeeR's reproduction command.
- **Licences:**
  - Weights licences for HULC, MCIL, MDT, SPIL and GR-1 (only the code is MIT/Apache).
  - SuSIE and GHIL-Glue HF weights declare no licence.
  - RoboVLMs code licence.
  - Whether CLIP-RT inherits DFN5B's `apple-amlr` licence.
  - RoboBrain2.0-3B's Apache tag vs its Qwen2.5-VL base licence.
- **CLIP-RT:** whether the 11.8 GB checkpoint includes optimizer state, and whether it can be loaded within 7.7 GB of WSL RAM (mmap untested).
- **Third-party LeRobot CALVIN datasets:** whether their `action` field is relative or absolute; the fps differences.
- **RLBench:** inference VRAM for every model, and 3DDA's eval flags (`max_tries`, `collision_checking`).
- **Absence claims** (searched but not exhaustive): no RT-1 CALVIN D→D number; no RT-1, SmolVLA or CLIP-RT RLBench numbers; no SmolVLA or CLIP-RT CALVIN numbers.
- **ALFRED:**
  - Inference VRAM of every model (no author states it).
  - Whether the old torch wheels (1.1 / 1.5 / 1.6 / 1.7.1) run on sm_89.
  - ~~Whether ai2thor 2.1.0 runs on the WSLg display~~ (now verified: yes; Entry 9).
  - EvalAI hosting.
  - CAPEAM validation numbers and Prompter valid-seen numbers.
  - EPA code.
  - Whether HLSM checkpoints exist elsewhere.
  - The exact contents of the E.T. Drive zip.
