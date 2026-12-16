# Show orchestrator job status (from runs/orchestrator/state.json) and the last orchestrator log lines.
$st = Get-Content D:\VLA-\runs\orchestrator\state.json -Raw | ConvertFrom-Json
$rows = foreach ($p in $st.PSObject.Properties) {
  $v = $p.Value
  $age = if ($v.started) { [math]::Round(((Get-Date).ToUniversalTime() - [DateTime]'1970-01-01').TotalSeconds - $v.started) / 3600 } else { $null }
  [pscustomobject]@{Job = $p.Name; Status = $v.status; Resource = $v.resource; Attempts = $v.attempts
                    HoursSinceStart = if ($v.status -eq 'running') { [math]::Round($age, 2) } else { '' } }
}
$rows | Format-Table -AutoSize | Out-String -Width 200
Get-Content D:\VLA-\runs\orchestrator\orchestrator.log -Tail 8
