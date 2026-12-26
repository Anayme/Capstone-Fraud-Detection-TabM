# Lancer depuis un DEUXIEME terminal. Ne pas interrompre le notebook 16.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$python = Join-Path $root "capstone_gpu\Scripts\python.exe"
$cal = Join-Path $root "Results\Revised\Calibration_CV"
$full = Join-Path $root "Results\Revised\TabM_V2_Full"
foreach ($f in @("17_tabm_v2_full_ulb.ipynb","18_calibration_bootstrap_v2_full_ulb.ipynb","ulb_v2_full.py","ulb_cv_calibration.py","ulb_stratified.py","ieee_common.py","ieee_common_v2.py","ieee_cv_calibration.py","bootstrap_ap.py","run_ieee_night.py")) {
    if (!(Test-Path -LiteralPath (Join-Path $PSScriptRoot $f))) { throw "Fichier manquant : $f" }
}
if (!(Test-Path -LiteralPath $python)) { throw "Environnement capstone_gpu introuvable." }
# Attendre la fin de nbconvert 16 (y compris la sauvegarde des outputs).
$running = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and
    $_.CommandLine -match 'nbconvert' -and
    $_.CommandLine -match '16_calibration_cv_ulb\.ipynb'
})
if ($running.Count -gt 0) {
    Write-Host "Calibration ULB encore en cours. Attente automatique de sa fin..." -ForegroundColor Cyan
    foreach ($proc in $running) {
        if (Get-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue) {
            Wait-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue
        }
    }
}
if (!(Test-Path -LiteralPath (Join-Path $cal "completed.pkl"))) {
    throw "Calibration ULB non terminee. Reprendre le notebook 16 avant de relancer ce script."
}
$folds = @(Get-ChildItem -LiteralPath $cal -Recurse -File -Filter "fold_*.pkl").Count
$cals = @(Get-ChildItem -LiteralPath $cal -Recurse -File -Filter "calibration.pkl").Count
if ($folds -ne 255 -or $cals -ne 85) { throw "Calibration ULB incomplete : $folds/255 folds, $cals/85 calibrateurs." }
Write-Host "Calibration ULB terminee. Lancement de V2 Full." -ForegroundColor Green
foreach ($nb in @("17_tabm_v2_full_ulb.ipynb","18_calibration_bootstrap_v2_full_ulb.ipynb")) {
    Write-Host "===== Execution : $nb =====" -ForegroundColor Cyan
    & $python -m nbconvert --to notebook --execute --inplace (Join-Path $PSScriptRoot $nb) '--ExecutePreprocessor.timeout=-1' '--ExecutePreprocessor.kernel_name=capstone_gpu'
    if ($LASTEXITCODE -ne 0) { throw "Erreur : $nb. Les sauvegardes sont conservees ; relancer le script apres verification." }
    Write-Host "Termine et sauvegarde : $nb" -ForegroundColor Green
    if ($nb -like "17*") {
        if (!(Test-Path -LiteralPath (Join-Path $full "completed.pkl"))) { throw "V2 Full incomplet." }
        $n = @(Import-Csv (Join-Path $full "cv_results.csv") | Where-Object state -eq "COMPLETE").Count
        $s = @(Import-Csv (Join-Path $full "training_runs.csv")).Count
        if ($n -ne 20 -or $s -ne 5) { throw "V2 Full incomplet : essais et graines." }
    }
}
Write-Host "Chaine terminee. Aucun score de test final." -ForegroundColor Green
