# Train the CALVIN executor for one split/seed (hvla/train/train_executor.py). Resumes from
# ckpt_last.pt if the run directory already exists.
# Usage: powershell -File D:\VLA-\scripts\train_calvin_executor.ps1 -Split task_D_D -Seed 0 [-Steps 40000]
param([string]$Split = "task_D_D", [int]$Seed = 0, [int]$Steps = 40000, [string]$Tag = "executor")
$env:HF_HOME = "D:\VLA-\.hf_cache"; $env:HF_HUB_OFFLINE = "1"
Set-Location D:\VLA-
$short = $Split -replace "task_", "" -replace "_D$", ""
$out = "runs/calvin/${Tag}_${short}_s${Seed}"
& .\.venv\Scripts\python.exe -m hvla.train.train_executor --split $Split --seed $Seed --steps $Steps --out $out
