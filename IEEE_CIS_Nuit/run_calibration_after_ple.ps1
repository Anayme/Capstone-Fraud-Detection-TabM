# A lancer depuis un deuxieme terminal PowerShell, sans interrompre PLE Full.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$python = Join-Path $root "capstone_gpu\Scripts\python.exe"
$nb = Join-Path $PSScriptRoot "13_calibration_cv_ieee_cis.ipynb"
$full = Join-Path $root "Results\IEEE_CIS\TabM_PLE_Full"
if (!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath $nb) -or !(Test-Path (Join-Path $PSScriptRoot "ieee_cv_calibration.py"))) {
    throw "Placer les trois fichiers dans IEEE_CIS_Nuit du projet."
}
if (!(Test-Path (Join-Path $PSScriptRoot "ieee_common_v2.py"))) {
    throw "Module ieee_common_v2.py manquant. Ne pas modifier l'ancien module."
}

# Le processus nbconvert du notebook 12 doit etre termine avant de lancer le 13.
$running = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and
    $_.CommandLine -match 'nbconvert' -and
    $_.CommandLine -match '12_tabm_ple_full_ieee_cis\.ipynb'
})
if ($running.Count -gt 0) {
    Write-Host "PLE Full encore en cours. Attente automatique de sa fin..." -ForegroundColor Cyan
    foreach ($proc in $running) {
        if (Get-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue) {
            Wait-Process -Id $proc.ProcessId -ErrorAction SilentlyContinue
        }
    }
}
# Ne pas demarrer si la recherche ou le reentrainement final a echoue.
foreach ($file in @("completed.pkl","cv_results.csv","training_runs.csv","comparison_summary.csv","validation_predictions.csv")) {
    if (!(Test-Path -LiteralPath (Join-Path $full $file))) {
        throw "PLE Full n'est pas termine : $file manque. Voir le premier terminal."
    }
}
$trials = @(Import-Csv (Join-Path $full "cv_results.csv") | Where-Object state -eq "COMPLETE")
$trained = @(Import-Csv (Join-Path $full "training_runs.csv"))
if ($trials.Count -ne 20 -or $trained.Count -ne 5) {
    throw "PLE Full incomplet : 20 essais et 5 graines attendus."
}
Write-Host "PLE Full termine : 20 essais, 5 graines. Lancement de la calibration CV." -ForegroundColor Green
& $python -m nbconvert --to notebook --execute --inplace $nb '--ExecutePreprocessor.timeout=-1' '--ExecutePreprocessor.kernel_name=capstone_gpu'
if ($LASTEXITCODE -ne 0) {
    throw "Calibration interrompue ou en erreur. Les folds sauvegardes restent disponibles."
}
Write-Host "Calibration CV terminee et notebook sauvegarde." -ForegroundColor Green
