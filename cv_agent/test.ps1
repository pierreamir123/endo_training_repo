# Self-checks, no AI model. The last one needs Docker Desktop.
#   .\cv_agent\test.ps1
$ErrorActionPreference = "Stop"
$py = "C:\Users\pierre bassily\miniconda3\envs\endo\python.exe"
foreach ($t in "classify.py", "review.py", "test_sessions.py", "test_budget.py", "test_mask_review.py", "test_agent.py") {
    & $py "$PSScriptRoot\$t"
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
