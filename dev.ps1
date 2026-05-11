$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$NpmPath = Join-Path $env:APPDATA "npm"
$VenvActivate = Join-Path $ProjectRoot "venv\Scripts\Activate.ps1"

if ((Test-Path $NpmPath) -and ($env:PATH -notlike "*$NpmPath*")) {
    $env:PATH += ";$NpmPath"
}

if (-not (Test-Path $VenvActivate)) {
    throw "Python virtual environment not found at $VenvActivate"
}

Set-Location $ProjectRoot
& $VenvActivate

$pythonVersion = python --version
$nodeVersion = node -v
$npmVersion = npm -v

Write-Host ""
Write-Host "Power trading dev environment ready."
Write-Host "Project: $ProjectRoot"
Write-Host "Active market folder: AESO"
Write-Host "Future/non-AESO plans: Post_AESO_plan"
Write-Host "$pythonVersion"
Write-Host "Node: $nodeVersion"
Write-Host "npm: $npmVersion"
Write-Host ""
Write-Host "Optional MCP sync: grapuco watch"
Write-Host "Open Claude Code from this shell when ready: claude"
