import io
import os
import torch

checkpoints = [
    (r"G:\My Drive\VLA-project\runs\alfred\flat_s_s0\ckpt_last.pt", 52275470),
    (r"G:\My Drive\VLA-project\runs\alfred\planner_g_s0\resume.pt", 297825792)
]

for path, expected_params in checkpoints:
    print(f"Checking {os.path.basename(path)}...")
    buf = io.BytesIO()
    with open(path, "rb") as f:
        while chunk := f.read(32 * 1024 * 1024):
            buf.write(chunk)
    buf.seek(0)
    ck = torch.load(buf, map_location="cpu")
    step = ck.get("step")
    params = sum(p.numel() for p in ck["model"].values())
    nans = sum(torch.isnan(p).sum().item() for p in ck["model"].values())
    infs = sum(torch.isinf(p).sum().item() for p in ck["model"].values())
    match = (params == expected_params)
    print(f"  Result: step={step}, params={params} (match={match}), NaNs={nans}, Infs={infs}")
