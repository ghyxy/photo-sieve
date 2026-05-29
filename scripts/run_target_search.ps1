param(
  [string]$InputDir = "wechat_decoded2",
  [string]$PositiveRefs = "gcy_target_matches_insightface\review_learning\active_positive_refs",
  [string]$NegativeRefs = "gcy_target_matches_insightface\review_learning\active_negative_refs",
  [string]$TargetConfig = "gcy_target_matches_insightface\review_learning\target_search_config.json",
  [string]$OutputRoot = "runs\wechat_decoded2",
  [int]$ScanWorkers = 8,
  [int]$BatchSize = 64
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$PythonExe = ".\.photo_env\Scripts\python.exe"
$CacheDir = Join-Path $OutputRoot "gcy_target_cache"
$TargetDir = Join-Path $OutputRoot "gcy_target_matches_hardneg"

$CommandArgs = @(
  ".\photo_workflow.py",
  "--input", $InputDir,
  "--mode", "target-search",
  "--target-engine", "insightface",
  "--target-face-dir", $PositiveRefs,
  "--target-negative-face-dir", $NegativeRefs,
  "--target-output", $TargetDir,
  "--output", $CacheDir,
  "--scan-workers", $ScanWorkers,
  "--batch-size", $BatchSize
)

if ($TargetConfig -and (Test-Path $TargetConfig)) {
  $CommandArgs += @("--target-config", $TargetConfig)
}

& $PythonExe @CommandArgs

Write-Host "Target search output: $TargetDir"
