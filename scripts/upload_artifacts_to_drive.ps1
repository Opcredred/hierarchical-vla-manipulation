# One-off (2026-09-25): upload the laptop's SMALL derived artefacts to Google Drive so Colab does not recompute them
# (~4 GB; Google Drive for desktop stages writes in a C: cache, so nothing large goes this way).
# NOT uploaded on purpose: CALVIN shards (Colab re-fetches them straight into Drive), fetch completion flags
# (*.complete: they would make Colab skip that fetch), remote-zip member tables (rebuilt in ~1 min), HF cache.
param([string]$Dst = "G:\My Drive\VLA-project")
if (-not (Test-Path "G:\My Drive")) { Write-Output "Google Drive not mounted"; exit 1 }
$free = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
if ($free -lt 12) { Write-Output "C: has only $free GB free; refusing (Drive stages uploads on C:)"; exit 1 }
Set-Location D:\VLA-
function Copy-Tree($src, $dst, $extra) {
  robocopy $src $dst /E /XF *.complete *_members.npz *.log *.tmp /R:3 /W:5 /NP /NFL /NDL /NJH /NJS @extra | Out-Null
  Write-Output "copied $src"
}
Copy-Tree "data\calvin\fetch_state\meta" "$Dst\data\calvin\fetch_state\meta" @()
Copy-Tree "data\calvin\labels" "$Dst\data\calvin\labels" @("/XD", "logs")
Copy-Tree "data\calvin\planner" "$Dst\data\calvin\planner" @()
Copy-Item "data\calvin\use_embeddings.npz", "data\calvin\official_eval_chains.json" "$Dst\data\calvin\" -Force
foreach ($r in @(@("runs\calvin\executor_D_s0", "ckpt_40000.pt"), @("runs\calvin\planner_full_D_s0", "ckpt_last.pt"),
                 @("runs\calvin\flat_D_s0", "ckpt_last.pt"))) {
  robocopy $r[0] "$Dst\$($r[0])" $r[1] config.json metrics.jsonl train.log /R:3 /W:5 /NP /NFL /NDL /NJH /NJS | Out-Null
  Write-Output "copied $($r[0]) ($($r[1]))"
}
Copy-Tree "results\calvin" "$Dst\results\calvin" @("/XD", "_*")
Write-Output "done; C: free now $([math]::Round((Get-PSDrive C).Free / 1GB, 1)) GB (Drive uploads in the background)"
