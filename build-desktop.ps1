# Bundle the Python desktop app and React screens for Windows
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (Test-Path dist/Attune/attune.db) {
    throw 'Build stopped to preserve session data. Move the used Attune folder out of dist first.'
}
npm.cmd ci --prefix app/ui --ignore-scripts
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
npm.cmd --prefix app/ui run build
if ($LASTEXITCODE) { throw 'React build failed' }
# Keep live model libraries out of the portable preview
python -m PyInstaller --exclude-module torch --exclude-module transformers --exclude-module sklearn --exclude-module scipy --exclude-module huggingface_hub --noconfirm --windowed --onedir --name Attune --icon app/ui/icons/pinwheel-dark.ico --add-data "app/ui/icons:app/ui/icons" --add-data "app/ui/index.html:app/ui" --add-data "app/ui/dist/app.js:app/ui/dist" dashboard.py
if ($LASTEXITCODE) { throw 'Windows build failed' }
Compress-Archive -Path dist/Attune -DestinationPath dist/Attune-Windows.zip -Force
