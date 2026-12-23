# Runs the four steps and the figures in order. Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File code\rev2\run_all.ps1
# Set $py to a Python with the packages in requirements.txt (geopandas is needed for the last two steps).
$py = "python"
$env:PYTHONUNBUFFERED = "1"
foreach ($s in "build_cubes", "train_eval", "flood_analysis", "validate_unosat") {
    & $py "code\rev2\$s.py" *> "run_log_rev2_$s.txt"
    if ($LASTEXITCODE -ne 0) { "$s FAILED (see run_log_rev2_$s.txt)"; exit 1 }
    "$s ok $(Get-Date -Format HH:mm)"
}
& $py "paper\make_figures_rev3.py" *> "run_log_rev2_figures.txt"
if ($LASTEXITCODE -ne 0) { "FIGURES FAILED"; exit 1 }
"DONE $(Get-Date -Format HH:mm)"
