# Run all checks by default. Use -Offline to skip Docker and the local test image.
param([switch]$Offline)
$ErrorActionPreference = "Stop"
$py = Join-Path $HOME "miniconda3/envs/endo/python.exe"
if (!(Test-Path $py)) { $py = "python" }
& $py -m unittest discover -s "$PSScriptRoot/tests" -t $PSScriptRoot -p "test_*.py"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
foreach ($t in "team.classify", "tracing.review", "test_agent.py") {
    $options = @()
    if ($Offline -and $t -eq "test_agent.py") { $options = @("--offline") }
    $file = @(if ($t -eq "test_agent.py") { "$PSScriptRoot/tests/$t" } else { "-m", $t })
    Push-Location $PSScriptRoot; & $py @file @options; Pop-Location
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& node --test "$PSScriptRoot/web/replay.test.mjs"
exit $LASTEXITCODE
