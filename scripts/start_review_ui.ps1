param(
  [string]$TargetOutput = "runs\wechat_decoded2\gcy_target_matches_hardneg",
  [string]$LearningRoot = "gcy_target_matches_insightface\review_learning",
  [int]$Port = 7860
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

& .\.photo_env\Scripts\python.exe .\review_target_matches.py `
  --target-output $TargetOutput `
  --learning-root $LearningRoot `
  --port $Port
