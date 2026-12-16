# Fetch the language-annotated frames of CALVIN D->D and ABC->D to the dataset SSD
# (approved decision D4, docs/DECISIONS.md), then verify every shard.
# Each split is re-run up to 4 times so shards that failed (network/SSD hiccups) are retried;
# completed shards are skipped automatically (manifest-based resume).
# Logs: D:\VLA-\data\calvin\fetch_state\fetch_<split>.log
# Run:  powershell -File D:\VLA-\scripts\fetch_calvin_all.ps1 [-Workers 6]
param([int]$Workers = 6, [string]$Out = "E:/VLA-DATASET/calvin")
Set-Location D:\VLA-
$py = "D:\VLA-\.venv\Scripts\python.exe"
foreach ($split in @("task_D_D", "task_ABC_D")) {
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        Write-Output "=== $split attempt $attempt ($(Get-Date -Format s))"
        & $py -m hvla.data.calvin_fetch --split $split --out $Out --workers $Workers
        if ($LASTEXITCODE -eq 0) { break }
        Write-Output "exit code $LASTEXITCODE -> retrying failed shards"
        Start-Sleep -Seconds 60
    }
    Write-Output "=== verify $split ($(Get-Date -Format s))"
    & $py -m hvla.data.calvin_fetch --split $split --out $Out --verify
    Write-Output "verify exit code: $LASTEXITCODE"
}
Write-Output "=== ALL DONE ($(Get-Date -Format s))"
