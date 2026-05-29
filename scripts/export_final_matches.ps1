param(
  [string]$TargetOutput = "runs\wechat_decoded2\gcy_target_matches_hardneg",
  [string]$LearningRoot = "gcy_target_matches_insightface\review_learning",
  [string]$OutputDir = "runs\wechat_decoded2\final_matches",
  [switch]$IncludeReviewCandidates
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$ArgsList = @(
  ".\export_target_results.py",
  "--target-output", $TargetOutput,
  "--learning-root", $LearningRoot,
  "--output", $OutputDir,
  "--clean-output"
)

if ($IncludeReviewCandidates) {
  $ArgsList += "--include-review-candidates"
}

& .\.photo_env\Scripts\python.exe @ArgsList
