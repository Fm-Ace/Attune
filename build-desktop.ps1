$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (Test-Path dist/Attune/attune.db) {
    throw 'Build stopped to preserve session data. Move the used Attune folder out of dist first.'
}
npm.cmd ci --prefix ui --ignore-scripts
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
npm.cmd --prefix ui run build
if ($LASTEXITCODE) { throw 'React build failed' }
python -m PyInstaller --noconfirm --windowed --onedir --name Attune --add-data "ui/index.html:ui" --add-data "ui/dist/app.js:ui/dist" dashboard.py
if ($LASTEXITCODE) { throw 'Windows build failed' }
Compress-Archive -Path dist/Attune -DestinationPath dist/Attune-Windows.zip -Force
