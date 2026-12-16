# Sequential GPU job queue for CALVIN D->D, seed 0 (one GPU job at a time; 6 GB VRAM).
# Waits for the running executor job, then trains: full planner, planner ablations
# (-memory, -vision, -PLAN tokens; approved A2), and the flat executor-only compound baseline (P2).
# Each job is skipped if its final checkpoint already exists (safe to re-run).
$env:HF_HOME = "D:\VLA-\.hf_cache"; $env:HF_HUB_OFFLINE = "1"
Set-Location D:\VLA-
$py = ".\.venv\Scripts\python.exe"
function Wait-Done($log) { while (-not ((Test-Path $log) -and (Select-String -Path $log -Pattern "^done:" -Quiet))) { Start-Sleep 60 } }
Wait-Done "runs/calvin/executor_D_s0/train.log"
$jobs = @(
  @{out = "runs/calvin/planner_full_D_s0";     args = @()},
  @{out = "runs/calvin/planner_nomem_D_s0";    args = @("--no-memory")},
  @{out = "runs/calvin/planner_novis_D_s0";    args = @("--no-vision")},
  @{out = "runs/calvin/planner_noplan_D_s0";   args = @("--no-plan-tokens")}
)
foreach ($j in $jobs) {
  if (Test-Path "$($j.out)/ckpt_last.pt") { Write-Output "skip $($j.out)"; continue }
  Write-Output "=== $(Get-Date -Format s) planner $($j.out)"
  & $py -m hvla.train.train_planner --split task_D_D --seed 0 --out $j.out @($j.args) *> "$($j.out).stdout.log"
}
if (-not (Test-Path "runs/calvin/flat_D_s0/ckpt_40000.pt")) {
  Write-Output "=== $(Get-Date -Format s) flat executor-only (compound) runs/calvin/flat_D_s0"
  & $py -m hvla.train.train_executor --split task_D_D --seed 0 --steps 40000 --text-mode compound --out runs/calvin/flat_D_s0 *> "runs/calvin/flat_D_s0.stdout.log"
}
Write-Output "=== $(Get-Date -Format s) queue done"
