# Uncached sequential READ throughput of the dataset SSD.
# Writes a 1 GiB file, then reads it with FILE_FLAG_NO_BUFFERING (0x20000000) so the Windows
# file cache cannot serve the reads. Chunk size is a multiple of the sector size (required).
# Run:  powershell -File D:\VLA-\feasibility\probe_ssd_read.ps1 [-Root E:\VLA-DATASET]
param([string]$Root = "E:\VLA-DATASET")
if (-not (Test-Path $Root)) { Write-Output "SSD NOT PRESENT: $Root"; exit 1 }
$f = Join-Path $Root "_readtest.bin"; $chunk = 16MB; $n = 64
$buf = New-Object byte[] $chunk; (New-Object Random 7).NextBytes($buf)
try {
    $fs = [IO.File]::Open($f, [IO.FileMode]::Create); for ($i = 0; $i -lt $n; $i++) { $fs.Write($buf, 0, $chunk) }; $fs.Close()
    $noBuf = [IO.FileOptions]0x20000000
    $fs = New-Object IO.FileStream($f, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None, 4096, $noBuf)
    $sw = [Diagnostics.Stopwatch]::StartNew(); $tot = 0
    while (($k = $fs.Read($buf, 0, $chunk)) -gt 0) { $tot += $k }
    $fs.Close(); $t = $sw.Elapsed.TotalSeconds
    Write-Output ("uncached sequential read {0:N0} MB in {1:N1}s = {2:N0} MB/s" -f ($tot / 1e6), $t, ($tot / 1e6 / $t))
} catch { Write-Output "READ TEST FAILED: $($_.Exception.Message)" }
finally { if ($fs) { $fs.Dispose() }; if (Test-Path $f) { Remove-Item $f -Force -Confirm:$false } }
