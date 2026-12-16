# Stop ALL compute cleanly enough to resume later with run_all.ps1: the orchestrator, its training
# processes, and the CALVIN simulator workers inside WSL. Completed work (checkpoints, finished chains,
# downloads) is kept; interrupted jobs resume from their last checkpoint.
$pidFile = "D:\VLA-\runs\orchestrator\orchestrator.pid"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
  $_.CommandLine -like '*hvla.orchestrate.run*' -or $_.CommandLine -like '*hvla.train.*' } | ForEach-Object {
  Stop-Process -Id $_.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue; Write-Output "stopped $($_.ProcessId): $($_.CommandLine.Substring(0, [Math]::Min(90, $_.CommandLine.Length)))" }
wsl -d Ubuntu -- pkill -f hvla.eval.calvin_vec_eval
wsl -d Ubuntu -- pkill -f calvin_vec_eval.sh
if (Test-Path $pidFile) { Remove-Item $pidFile -Confirm:$false }
Write-Output "all compute stopped; resume with: powershell -File D:\VLA-\scripts\run_all.ps1"
