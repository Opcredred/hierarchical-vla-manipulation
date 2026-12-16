"""Export the 1000 official CALVIN evaluation chains (+ initial conditions) and the official
validation sentences to data/calvin/official_eval_chains.json, so Windows-side tools (e.g. USE
embedding precomputation for RT-1) can use them without the simulator. Values are produced by the
official calvin_agent.evaluation.multistep_sequences.get_sequences(1000), unchanged.
Run (WSL 'calvin'): bash scripts/wsl_calvin_env.sh -m hvla.calvin.export_eval_chains
"""
import json
import os

from calvin_agent.evaluation.multistep_sequences import get_sequences
from omegaconf import OmegaConf

from hvla import paths
from hvla.calvin import sim
from hvla.eval.calvin_eval import CONNECTIVE

val = OmegaConf.to_container(OmegaConf.load(sim.CALVIN_ROOT / "calvin_models/conf/annotations/new_playtable_validation.yaml"))
seqs = get_sequences(1000)
out = {"connective": CONNECTIVE, "val_annotations": val,
       "chains": [{"initial_state": init, "subtasks": list(ch),
                   "p2_instruction": CONNECTIVE.join(val[t][0] for t in ch)} for init, ch in seqs]}
json.dump(out, open(paths.CALVIN_EVAL_CHAINS, "w"), indent=1)
print("exported", len(out["chains"]), "chains")
os._exit(0)
