param(
    [switch]$RunExperiments,
    [switch]$ExportResults,
    [switch]$RunTests,
    [int]$Port = 8501
)

Write-Host "=================================================="
Write-Host "Tor Relay Departure Case Study (CN Research)"
Write-Host "=================================================="

$PythonExe = ".\.venv\Scripts\python.exe"
$StreamlitExe = ".\.venv\Scripts\streamlit.exe"

if ($RunTests) {
    Write-Host "Running comprehensive test suite..."
    & $PythonExe -m pytest -v
    exit $LASTEXITCODE
}

if ($RunExperiments) {
    Write-Host "Running end-to-end experiment pipeline..."
    & $PythonExe scripts/run_experiments.py --overwrite
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if ($ExportResults) {
    Write-Host "Exporting publication tables and static figures..."
    & $PythonExe scripts/export_results.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Launching Streamlit Research Dashboard on port $Port..."
& $StreamlitExe run dashboard/app.py --server.port $Port
