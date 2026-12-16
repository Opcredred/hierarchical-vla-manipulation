# Full data preparation for one CALVIN split after its fetch has finished (and verified):
#   1. local hot copy of shards on D: (robocopy, SSD-disconnect tolerant)
#   2. oracle labels for training + validation windows (WSL, 4 simulator workers)
#   3. planner/flat chain composition (WSL, official task model)
#   4. frozen DINOv2 planner features (Windows GPU)
#   5. USE embeddings for any new instruction strings (TF-CPU venv)
# Usage: powershell -File D:\VLA-\scripts\prepare_calvin_split.ps1 -Split task_ABC_D [-WaitForFetch]
param([Parameter(Mandatory = $true)][string]$Split, [switch]$WaitForFetch)
$env:HF_HOME = "D:\VLA-\.hf_cache"; $env:HF_HUB_OFFLINE = "1"
Set-Location D:\VLA-
if ($WaitForFetch) {
  while (-not (Select-String -Path data\calvin\fetch_state\fetch_all_driver.log -Pattern "verify $Split" -Quiet)) { Start-Sleep 60 }
  Write-Output "$(Get-Date -Format s) fetch of $Split finished"
}
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\sync_calvin_shards.ps1 -Split $Split
foreach ($p in @("training", "validation")) {
  Write-Output "$(Get-Date -Format s) labels $Split/$p"
  wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/calvin_labels.sh $Split $p 4
  Write-Output "$(Get-Date -Format s) compose chains $Split/$p"
  wsl -d Ubuntu -- bash /mnt/d/VLA-/scripts/wsl_calvin_env.sh -m hvla.calvin.compose_chains --split $Split --part $p
  Write-Output "$(Get-Date -Format s) planner features $Split/$p"
  & .\.venv\Scripts\python.exe -m hvla.data.planner_features --split $Split --part $p
}
& .\.venv_tf\Scripts\python.exe hvla\tools\use_embeddings.py
Write-Output "$(Get-Date -Format s) prepare $Split done"
