param(
  [string]$TargetOutput = "runs\wechat_decoded2\gcy_target_matches_hardneg",
  [string]$LearningRoot = "gcy_target_matches_insightface\review_learning",
  [string]$OutputDir = "runs\wechat_decoded2\gcy_target_matches_hardneg\calibration_report",
  [switch]$ApplyConfig,
  [string]$ConfigOutput = "gcy_target_matches_insightface\review_learning\target_search_config.json"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$CommandArgs = @(
  ".\calibration_report.py",
  "--target-output", $TargetOutput,
  "--learning-root", $LearningRoot,
  "--output-dir", $OutputDir
)

if ($ApplyConfig) {
  $CommandArgs += @("--apply-config", "--config-output", $ConfigOutput)
}

& .\.photo_env\Scripts\python.exe @CommandArgs
