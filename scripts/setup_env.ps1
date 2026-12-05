<#
.SYNOPSIS  Create the virtual environment, install packages (wheels only), verify, pin.
.USAGE     From the project root in PowerShell:  .\scripts\setup_env.ps1
           Optional: .\scripts\setup_env.ps1 -PythonVersion 3.14   (documented fallback)
#>
param([string]$PythonVersion = "3.15")

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "Using Python launcher for version $PythonVersion"
py -$PythonVersion --version

if (Test-Path .venv) { Write-Host ".venv already exists - reusing it" }
else { py -$PythonVersion -m venv .venv }

$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# --only-binary=:all: makes a missing cp315 wheel FAIL LOUDLY instead of compiling from source.
& $py -m pip install --only-binary=:all: -r requirements.in

& $py -m ipykernel install --user --name bikeshare --display-name "Python (Bikeshare)"

& $py main.py check
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nCheck FAILED - NOT pinning. Copy the FAIL lines and send them to me." -ForegroundColor Red
    exit 1
}

& $py -m pip freeze | Out-File -Encoding utf8 requirements.txt
Write-Host "`nPinned versions written to requirements.txt" -ForegroundColor Green
& $py -m pytest -q
