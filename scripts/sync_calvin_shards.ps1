# Copy CALVIN shards from the dataset SSD to the local NVMe (D:) for fast random-access training.
# The SSD (~39 MB/s, USB, may disconnect) stays the archive; D:\VLA-\data\calvin\shards is the hot copy.
# robocopy retries on errors (e.g. SSD reconnect) and skips files already copied.
# Usage: powershell -File D:\VLA-\scripts\sync_calvin_shards.ps1 -Split task_D_D
param([Parameter(Mandatory = $true)][string]$Split,
      [string]$Src = "E:\VLA-DATASET\calvin", [string]$Dst = "D:\VLA-\data\calvin\shards")
if (-not (Test-Path "$Src\$Split")) { Write-Output "SSD/split not present: $Src\$Split"; exit 1 }
foreach ($part in @("training", "validation")) {
    robocopy "$Src\$Split\$part" "$Dst\$Split\$part" "shard_*.npz" /R:20 /W:30 /NP /NFL /NDL /MT:4 | Select-Object -Last 12
}
$n = (Get-ChildItem "$Dst\$Split" -Recurse -Filter "shard_*.npz").Count
$gb = [math]::Round(((Get-ChildItem "$Dst\$Split" -Recurse -Filter "shard_*.npz" | Measure-Object Length -Sum).Sum / 1GB), 2)
Write-Output "local copy: $n shards, $gb GB in $Dst\$Split"
