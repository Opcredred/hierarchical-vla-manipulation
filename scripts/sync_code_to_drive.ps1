# Mirror the CODE (not data) from D:\VLA- to Google Drive so Colab sessions run the current version (decision D12).
# Only small text files are copied: Google Drive for desktop stages writes in a cache on C:, so no large data
# ever goes through this laptop. Colab writes big data straight into Drive.
# Target: G:\My Drive\VLA-project\repo   (Colab path: /content/drive/MyDrive/VLA-project/repo)
param([string]$Dst = "G:\My Drive\VLA-project\repo")
if (-not (Test-Path "G:\My Drive")) { Write-Output "Google Drive (G:\My Drive) not mounted"; exit 1 }
New-Item -ItemType Directory -Force $Dst | Out-Null
foreach ($d in @("hvla", "scripts", "colab", "docs")) {
  if (Test-Path "D:\VLA-\$d") {
    # *.ipynb excluded: the live notebook is edited in Colab (Drive notebooks/VLA_colab.ipynb, Entry 41) and must never
    # be overwritten by the laptop; the local colab/*.ipynb are snapshots only.
    robocopy "D:\VLA-\$d" "$Dst\$d" /MIR /XD __pycache__ /XF *.pyc *.log *.ipynb /R:3 /W:5 /NP /NFL /NDL /NJH /NJS | Out-Null
  }
}
Copy-Item D:\VLA-\README.md, D:\VLA-\RESEARCH_LOG.md $Dst -Force
$n = (Get-ChildItem $Dst -Recurse -File).Count
$mb = [math]::Round(((Get-ChildItem $Dst -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), 2)
Write-Output "synced code to $Dst : $n files, $mb MB"
