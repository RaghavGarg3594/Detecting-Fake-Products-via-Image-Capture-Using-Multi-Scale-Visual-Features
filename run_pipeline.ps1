# Starts (or resumes) the detached experiment pipeline. Safe to run repeatedly:
# finished stages are skipped (results/_state/*.done) and a lock prevents double runs.
# Progress: Get-Content logs\orchestrator.log -Tail 20 ; per-stage logs in logs\stage_<name>.log
$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path (Split-Path -Parent $repo) ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Start-Process -FilePath $py -ArgumentList '-m','src.fakeprod.orchestrate' -WorkingDirectory $repo -WindowStyle Hidden
Start-Process -FilePath $py -ArgumentList '-m','src.fakeprod.orchestrate','--lane','frozen' -WorkingDirectory $repo -WindowStyle Hidden
Start-Process -FilePath $py -ArgumentList '-m','src.fakeprod.orchestrate','--lane','combined' -WorkingDirectory $repo -WindowStyle Hidden
Start-Process -FilePath $py -ArgumentList '-m','src.fakeprod.orchestrate','--lane','extra' -WorkingDirectory $repo -WindowStyle Hidden
Write-Output "Pipeline orchestrator launched. Tail logs\orchestrator.log for progress."
