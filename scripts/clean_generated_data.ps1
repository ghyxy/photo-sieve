param(
  [string]$OutputRoot = "runs\wechat_decoded2",
  [string]$LearningRoot = "gcy_target_matches_insightface\review_learning",
  [string]$FinalOutput = "runs\wechat_decoded2\final_matches",
  [string]$BroadOutput = "photo_workflow_output",
  [switch]$DryRun,
  [string]$Confirm = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$ArgsList = @(
  ".\clean_generated_data.py",
  "--output-root", $OutputRoot,
  "--learning-root", $LearningRoot,
  "--final-output", $FinalOutput,
  "--broad-output", $BroadOutput,
  "--include-legacy"
)

if ($DryRun) {
  $ArgsList += "--dry-run"
}

if ($Confirm) {
  $ArgsList += @("--confirm", $Confirm)
}

& .\.photo_env\Scripts\python.exe @ArgsList
