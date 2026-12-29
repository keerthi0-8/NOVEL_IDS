$ErrorActionPreference = "Stop"
$root = "C:\Users\VaishnaviP\OneDrive\Desktop\Documents\NOVEL_IDS_Project"
$python = Join-Path $root ".venv\Scripts\python.exe"
$hgb = Join-Path $root "novel_ids_experimental\improve\phase3_hgb_ensembles.py"
$select = Join-Path $root "novel_ids_experimental\improve\phase3_ensemble_select.py"
$out = "C:\NOVEL_IDS_runs\improve_20261223\phase3"
$log = Join-Path $out "phase3_orchestrator.log"
function Write-Log([string]$message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $message
    Write-Output $line
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}
Write-Log "ORCHESTRATOR_START waiting for current HGB PID 11624; no parallel heavy job."
while (Get-Process -Id 11624 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 15 }
$statePath = Join-Path $out "phase3_hgb_progress.json"
$state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
$attempt = 0
while ($state.status -ne "PHASE3_HGB_COMPLETE" -and $attempt -lt 1) {
    $attempt++
    Write-Log "HGB_INCOMPLETE attempt=$attempt; wait 120 seconds then resume."
    Start-Sleep -Seconds 120
    Set-Location -LiteralPath $root
    & $python $hgb --resume
    $code = $LASTEXITCODE
    Write-Log "HGB_RESUME_EXIT_CODE=$code"
    $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    if ($code -ne 0 -and $state.status -eq "PHASE3_HGB_COMPLETE") { break }
}
if ($state.status -ne "PHASE3_HGB_COMPLETE") {
    Write-Log "HGB did not reach complete after 3 resume attempts; state retained for next continuation."
    exit 3
}
Write-Log "HGB_COMPLETE_CONFIRMED; wait 120 seconds before ensemble selection."
Start-Sleep -Seconds 120
Set-Location -LiteralPath $root
for ($attempt = 1; $attempt -le 2; $attempt++) {
    & $python $select
    $code = $LASTEXITCODE
    Write-Log "ENSEMBLE_EXIT_CODE=$code attempt=$attempt"
    if ($code -eq 0) { break }
    if ($attempt -lt 2) {
        Write-Log "ENSEMBLE_TRANSIENT_RETRY_WAIT_120_SECONDS"
        Start-Sleep -Seconds 120
    }
}
if ($code -ne 0) { exit $code }
Write-Log "PHASE3_COMPLETE"
exit 0
