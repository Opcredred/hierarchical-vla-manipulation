"""CPU-only checks of the ALFRED pipeline changes (RESEARCH_LOG Entry 43, docs/ALFRED_REVIEW.md):
  1. shift_frame_and_mask: the 16x16 soft mask label follows the shifted content (a bright square; the pooled
     label is translated by sub-cell amounts, so edges blur: checked by L1 vs unshifted, mass, peak location);
  2. lang_text: the D19 'g' / 's' language inputs;
  3. ALFREDDataset on a tiny synthetic store: text of the three modes (subgoal / goal / goal_steps), done samples.
Run: .venv\\Scripts\\python -m hvla.tests.test_alfred_pipeline
"""
import io
import json
import os
import tempfile

import numpy as np
import torch
from PIL import Image


def test_shift_mask():
    from hvla.alfred.common import mask_to_grid
    from hvla.train.train_alfred_executor import shift_frame_and_mask
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    B, S, pad = 16, 300, 15
    frames, masks = torch.zeros(B, 3, S, S), torch.zeros(B, 16, 16)
    for b in range(B):
        x0, y0 = rng.integers(40, S - 80, 2)
        full = np.zeros((S, S), np.uint8)
        full[y0:y0 + 40, x0:x0 + 40] = 1
        frames[b, :, y0:y0 + 40, x0:x0 + 40] = 1.0
        masks[b] = torch.from_numpy(mask_to_grid(full))
    f2, m2 = shift_frame_and_mask(frames, masks, pad)
    # The label is a pooled 16x16 grid (18.75 px cells) translated by sub-cell amounts, so it is blurred at the
    # edges; what matters for va_interact (object chosen by IoU) is that it follows the object: much closer to the
    # true pooled mask than the unshifted label, same mass, peak within one cell of the true peak region.
    l1, l1_unshifted, near, mass = [], [], 0, []
    for b in range(B):
        ref = mask_to_grid((f2[b, 0] > 0.5).numpy().astype(np.uint8))      # where the square really is now
        lab = m2[b].numpy()
        l1.append(np.abs(ref - lab).sum()); l1_unshifted.append(np.abs(ref - masks[b].numpy()).sum())
        pk = np.unravel_index(np.argmax(lab), lab.shape)
        ys, xs = np.nonzero(ref >= ref.max() - 1e-6)
        near += int(min(max(abs(pk[0] - y), abs(pk[1] - x)) for y, x in zip(ys, xs)) <= 1)
        mass.append(abs(lab.sum() - ref.sum()) / ref.sum())
    print(f"shift_frame_and_mask: L1 to true pooled mask {np.mean(l1):.2f} (unshifted label {np.mean(l1_unshifted):.2f}), "
          f"mass error {np.mean(mass):.1%}, label peak within 1 cell of the true peak {near}/{B}")
    assert np.mean(l1) < 0.6 * np.mean(l1_unshifted) and np.mean(mass) < 0.03 and near == B


def test_lang_text():
    from hvla.alfred.common import lang_text
    g = lang_text("  Put a clean mug on the table. ", ["Turn left.", "Pick up  the mug."], "g")
    s = lang_text("Put a clean mug on the table.", ["Turn left.", "Pick up  the mug."], "s")
    assert g == "Put a clean mug on the table.", g
    assert s == "Put a clean mug on the table. Steps: Turn left. Pick up the mug.", s
    print("lang_text:", repr(s))


def test_dataset_modes():
    d = tempfile.mkdtemp()
    os.environ["HVLA_ALFRED_STORE"] = d
    import importlib
    import hvla.alfred.store as store
    importlib.reload(store)
    sd = os.path.join(d, "train")
    os.makedirs(sd)
    trajs, frames, cols = [], [], {k: [] for k in ("traj", "t", "action", "high_idx", "mask_row")}
    for i in range(40):                         # 40 trajectories, 3 actions each (sub-goals 0,0,1)
        trajs.append({"name": f"tr{i}", "task_type": "pick_and_place_simple", "scene": 1,
                      "goals": [f"goal {i} a", f"goal {i} b"], "steps": [["step A1", "step A2"], ["step B1", "step B2"]],
                      "subgoals": ["GotoLocation table", "PickupObject mug"], "frame0": len(frames), "n_actions": 3})
        for t, (act, hi) in enumerate([(0, 0), (5, 0), (1, 1), (-1, -1)]):
            buf = io.BytesIO(); Image.fromarray(np.full((300, 300, 3), t * 40, np.uint8)).save(buf, format="JPEG")
            frames.append(buf.getvalue())
            cols["traj"].append(i); cols["t"].append(t); cols["action"].append(act); cols["high_idx"].append(hi)
            cols["mask_row"].append(0 if act == 5 else -1)
    off = np.cumsum([0] + [len(f) for f in frames]).astype(np.int64)
    open(os.path.join(sd, "frames.bin"), "wb").write(b"".join(frames))
    np.save(os.path.join(sd, "frames_off.npy"), off)
    np.savez(os.path.join(sd, "arrays.npz"), **{k: np.asarray(v, np.int32) for k, v in cols.items()})
    np.save(os.path.join(sd, "masks.npy"), np.ones((1, 16, 16), np.float16))
    json.dump(trajs, open(os.path.join(sd, "trajs.json"), "w"))
    ex = store.ALFREDDataset("train", "subgoal", "all")
    g = store.ALFREDDataset("train", "goal", "all")
    s = store.ALFREDDataset("train", "goal_steps", "all")
    assert len(ex) == 40 * (3 + 2) and len(g) == len(s) == 40 * (3 + 1), (len(ex), len(g), len(s))
    texts_ex = {ex[j]["text"] for j in range(len(ex))}
    assert texts_ex == {"GotoLocation table", "PickupObject mug"}, texts_ex
    tg = g[0]["text"]; ts = s[0]["text"]
    assert tg.startswith("goal ") and "Steps:" not in tg, tg
    assert ts.startswith("goal ") and ("Steps: step A1 step A2" in ts or "Steps: step B1 step B2" in ts), ts
    # the annotation's goal and its steps come from the SAME annotation
    for j in range(len(s)):
        t = s[j]["text"]
        assert (" a Steps: step A1" in t) or (" b Steps: step B1" in t), t
    done = [ex[j] for j in range(len(ex)) if ex[j]["done"] == 1.0]
    assert len(done) == 80 and all(x["action"] == -1 for x in done)
    print(f"ALFREDDataset: subgoal {len(ex)} samples, goal {len(g)}, goal_steps {len(s)}; e.g. {ts!r}")


if __name__ == "__main__":
    test_shift_mask()
    test_lang_text()
    test_dataset_modes()
    print("ALFRED PIPELINE TESTS PASSED")
