# Feasibility probe for the external dataset SSD (E:\VLA-DATASET).
# Reports volume info + free space, then measures sequential write/read throughput with a
# 2 GiB file (unbuffered write-through, so the numbers reflect the device, not the RAM cache).
# Stops cleanly if the drive is missing or disconnects mid-test.
# Run:  powershell -File D:\VLA-\feasibility\probe_ssd.ps1 [-Root E:\VLA-DATASET] [-SizeGiB 2]
param([string]$Root = "E:\VLA-DATASET", [int]$SizeGiB = 2)

if (-not (Test-Path $Root)) { Write-Output "SSD NOT PRESENT: $Root"; exit 1 }
$letter = $Root.Substring(0, 1)
$vol = Get-Volume -DriveLetter $letter
$disk = Get-Partition -DriveLetter $letter | Get-Disk
Write-Output ("volume: label='{0}' fs={1} type={2} health={3} size={4:N1} GB free={5:N1} GB" -f `
    $vol.FileSystemLabel, $vol.FileSystem, $vol.DriveType, $vol.HealthStatus, ($vol.Size / 1GB), ($vol.SizeRemaining / 1GB))
Write-Output ("disk:   '{0}' bus={1} media={2} status={3}" -f $disk.FriendlyName, $disk.BusType, $disk.MediaType, $disk.OperationalStatus)
Write-Output "existing content of ${Root}:"
Get-ChildItem -Force $Root | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize | Out-String | Write-Output

$f = Join-Path $Root "_speedtest.bin"
$chunk = 64MB; $n = [int]($SizeGiB * 1024 / 64)
$buf = New-Object byte[] $chunk; (New-Object Random 42).NextBytes($buf)
try {
    # WriteThrough bypasses the OS write cache so the timing is device-bound
    $fs = New-Object IO.FileStream($f, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::None, 1MB, [IO.FileOptions]::WriteThrough)
    $sw = [Diagnostics.Stopwatch]::StartNew()
    for ($i = 0; $i -lt $n; $i++) { $fs.Write($buf, 0, $chunk) }
    $fs.Flush($true); $fs.Close(); $w = $sw.Elapsed.TotalSeconds
    # read back (may be partly served from RAM cache; reported as an upper bound)
    $fs = [IO.File]::OpenRead($f); $sw.Restart()
    while ($fs.Read($buf, 0, $chunk) -gt 0) {}
    $fs.Close(); $r = $sw.Elapsed.TotalSeconds
    Write-Output ("sequential write {0} GiB: {1:N1}s = {2:N0} MB/s | read-back: {3:N1}s = {4:N0} MB/s (upper bound, cache)" -f `
        $SizeGiB, $w, ($SizeGiB * 1073.7 / $w), $r, ($SizeGiB * 1073.7 / $r))
} catch {
    Write-Output "SPEED TEST FAILED (drive disconnected?): $($_.Exception.Message)"
} finally {
    if ($fs) { $fs.Dispose() }
    if (Test-Path $f) { Remove-Item $f -Force -Confirm:$false }
}

# small-file test: CALVIN stores one ~290 KB .npz per frame
$d = Join-Path $Root "_smallfiles"; New-Item -ItemType Directory -Force $d | Out-Null
$small = New-Object byte[] (290KB); (New-Object Random 1).NextBytes($small)
try {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    for ($i = 0; $i -lt 500; $i++) { [IO.File]::WriteAllBytes((Join-Path $d "f$i.npz"), $small) }
    $t = $sw.Elapsed.TotalSeconds
    Write-Output ("small files: 500 x 290 KB written in {0:N1}s = {1:N0} files/s ({2:N0} MB/s)" -f $t, (500 / $t), (500 * 0.297 / $t))
} catch {
    Write-Output "SMALL-FILE TEST FAILED: $($_.Exception.Message)"
} finally {
    if (Test-Path $d) { Remove-Item -Recurse -Force $d -Confirm:$false }
}
