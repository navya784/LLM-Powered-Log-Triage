# Regenerates the HDFS_2k and BGL_2k reports with the CURRENT code (run from the member1_log_intel folder,
# venv active, datasets downloaded into .\data). Stops at the first failure.
$ErrorActionPreference = "Stop"
$sha = (git rev-parse HEAD) 2>$null
Write-Host "commit: $sha"
foreach ($ds in @("hdfs", "bgl")) {
    $cfg = "configs\$ds.yaml"
    Write-Host "=== $ds ==="
    log-intel run --config $cfg
    if ($LASTEXITCODE -ne 0) { throw "run failed for $ds (exit $LASTEXITCODE)" }
    $out = if ($ds -eq "hdfs") { "runs\hdfs_2k" } else { "runs\bgl_2k" }
    log-intel validate "$out\events.jsonl"
    log-intel verify "$out\manifest.json"
    log-intel report $out | Out-File -Encoding utf8 "$out\REPORT.md"
    Write-Host "wrote $out\REPORT.md"
}
