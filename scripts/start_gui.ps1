param(
  [int]$Port = 7859,
  [switch]$Open
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

$ArgsList = @(".\photo_workflow_gui.py", "--port", "$Port")
if ($Open) {
  $ArgsList += "--open"
}

& .\.photo_env\Scripts\python.exe @ArgsList
