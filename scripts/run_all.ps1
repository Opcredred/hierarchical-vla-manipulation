# Start (or resume) ALL registered compute: training + evaluation, breadth-first (decisions D10/D11).
# Safe to run any time: finished jobs are skipped, interrupted jobs resume from their checkpoints,
# and a second copy refuses to start while one is running.
# After a reboot or stop_all.ps1, just run this again.
Set-Location D:\VLA-
$log = "D:\VLA-\runs\orchestrator\orchestrator.stdout.log"
New-Item -ItemType Directory -Force "D:\VLA-\runs\orchestrator" | Out-Null
Start-Process -FilePath "D:\VLA-\.venv\Scripts\python.exe" -ArgumentList "-m", "hvla.orchestrate.run" `
  -WorkingDirectory "D:\VLA-" -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err"
Write-Output "orchestrator started; status: powershell -File D:\VLA-\scripts\status.ps1"
