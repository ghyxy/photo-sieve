param(
  [ValidateSet("gpu", "cpu")]
  [string]$Profile = "gpu",
  [string]$Venv = ".photo_env"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $RepoRoot

if ($Profile -eq "gpu") {
  $Requirements = "requirements-win-gpu.txt"
} else {
  $Requirements = "requirements-cpu.txt"
}

if (-not (Test-Path $Venv)) {
  $python = Get-Command py -ErrorAction SilentlyContinue
  if ($python) {
    & py -3.12 -m venv $Venv
    if ($LASTEXITCODE -ne 0) {
      & python -m venv $Venv
    }
  } else {
    & python -m venv $Venv
  }
}

$PythonExe = Join-Path $Venv "Scripts\python.exe"
& $PythonExe -m pip install --upgrade pip
& $PythonExe -m pip install -r $Requirements

Write-Host "Environment ready: $PythonExe"
