# Run all checks by default. Use -Offline to skip Docker and the local test image.
param([switch]$Offline)
$ErrorActionPreference = "Stop"
$py = Join-Path $HOME "miniconda3/envs/endo/python.exe"
if (!(Test-Path $py)) { $py = "python" }
& $py -m unittest discover -s $PSScriptRoot -p "test_*.py"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
foreach ($t in "classify.py", "review.py", "test_agent.py") {
    $options = @()
    if ($Offline -and $t -eq "test_agent.py") { $options = @("--offline") }
    & $py "$PSScriptRoot/$t" @options
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& node --test "$PSScriptRoot/web/replay.test.mjs"
exit $LASTEXITCODE
