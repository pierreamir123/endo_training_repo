# Start the canal app on http://127.0.0.1:7861 and open it. Ctrl+C stops it.
# Usage:
#   .\cv_agent\run.ps1            # start
#   .\cv_agent\run.ps1 -Build     # rebuild the web UI first
param([switch]$Build)
$ErrorActionPreference = "Stop"
$py = "C:\Users\pierre bassily\miniconda3\envs\endo\python.exe"
$url = "http://127.0.0.1:7861"

if ($Build -or -not (Test-Path "$PSScriptRoot\web\dist\index.html")) {
    Push-Location "$PSScriptRoot\web"
    try {
        if (-not (Test-Path node_modules)) { npm ci; if ($LASTEXITCODE) { throw "npm ci failed" } }
        npm run build; if ($LASTEXITCODE) { throw "web build failed" }
    } finally { Pop-Location }
}
function Test-Docker { cmd /c "docker info >nul 2>&1"; return $LASTEXITCODE -eq 0 }
if (-not (Test-Docker)) {
    Write-Host "Starting Docker Desktop (the analysis needs it)..."
    # A socket left behind by a crash stops Docker from starting ("remove ...\dockerInference: cannot be accessed").
    # The engine is not answering, so close what is left of it and set that folder (only sockets) aside.
    Get-Process "Docker Desktop", "com.docker.backend" -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep 3
    $run = "$env:LOCALAPPDATA\Docker\run"
    if (Test-Path $run) { Rename-Item $run "run.broken-$(Get-Date -Format yyyyMMddHHmmss)" }
    Start-Process "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
    foreach ($i in 1..60) { Start-Sleep 3; if (Test-Docker) { break } }
    if (-not (Test-Docker)) { throw "Docker did not start. Open Docker Desktop, fix what it reports, run this again." }
}

if (Get-NetTCPConnection -LocalPort 7861 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Already running at $url (stop that one first to pick up code changes)."
    Start-Process $url
    exit 0
}
# open the browser once the server answers
$null = Start-Job -ArgumentList $url {
    param($u)
    foreach ($i in 1..60) {
        Start-Sleep 1
        try { $null = Invoke-WebRequest $u -UseBasicParsing; Start-Process $u; break } catch {}
    }
}
& $py "$PSScriptRoot\server.py"
exit $LASTEXITCODE
