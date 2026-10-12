# Setup virtual environment and install dependencies
Write-Host "Creating Python virtual environment in .venv..."
python -m venv .venv

Write-Host "Activating virtual environment and upgrading pip..."
& .\.venv\Scripts\Activate.ps1
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "Installing requirements..."
& .\.venv\Scripts\pip.exe install -r requirements.txt

Write-Host "Environment setup complete."
