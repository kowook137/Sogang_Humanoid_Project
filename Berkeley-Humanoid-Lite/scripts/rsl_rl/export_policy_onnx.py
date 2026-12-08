"""Export an rsl-rl actor (MLP 256-128-128, ELU) to ONNX for the real-robot RlController.

Isaac Lab stacks observation history TERM-major (per term: oldest..newest frame), while
berkeley_humanoid_lite_lowlevel RlController stacks it FRAME-major (oldest..newest frame, each frame = the
45-dim observation [cmd 3, ang_vel 3, gravity 3, joint_pos 12, joint_vel 12, last_action 12]).
The first-layer columns are permuted here so the exported model takes the RlController layout.
With --history 1 (no history) this is a plain export.

usage (repo root, Isaac python with torch):
  python scripts/rsl_rl/export_policy_onnx.py <model.pt> <out.onnx> [--history 10]
Then in the lowlevel yaml: num_observations 45, history_length = history - 1.
"""
import argparse
import copy

import torch
import torch.nn as nn

DIMS = [3, 3, 3, 12, 12, 12]

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("out")
ap.add_argument("--history", type=int, default=1)
a = ap.parse_args()
H, F = a.history, sum(DIMS)

sd = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
actor = {k[6:]: v for k, v in sd.items() if k.startswith("actor.")}
W = actor["0.weight"]
assert W.shape[1] == F * H, f"first layer takes {W.shape[1]} inputs, expected {F}x{H}"

perm = []                       # perm[frame-major index] = term-major index
for f in range(H):
    n = 0
    for d in DIMS:
        perm += [n + f * d + j for j in range(d)]
        n += H * d
actor["0.weight"] = W[:, perm]

m = nn.Sequential(nn.Linear(F * H, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
                  nn.Linear(128, 12))
m.load_state_dict(actor)
m.eval()

# self-check: frame-major input through the exported weights == term-major input through the original
x_frame = torch.randn(3, F * H)
x_term = x_frame[:, torch.argsort(torch.tensor(perm))]
ref = copy.deepcopy(m)
ref_sd = dict(actor); ref_sd["0.weight"] = W
ref.load_state_dict(ref_sd)
with torch.no_grad():
    err = (m(x_frame) - ref(x_term)).abs().max().item()
assert err < 1e-4, err   # float32 summation-order rounding only

torch.onnx.export(m, torch.zeros(1, F * H), a.out, input_names=["obs"], output_names=["actions"], opset_version=11)
print(f"exported {a.out}: input {F}x{H} frame-major, layout check max err {err:.2e}")
