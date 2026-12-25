$ProjectRoot = $PSScriptRoot
$VenvDir = Join-Path $ProjectRoot '.venv'
$VenvScripts = Join-Path $VenvDir 'Scripts'

if (-not (Test-Path -LiteralPath (Join-Path $VenvScripts 'python.exe'))) {
    throw "Virtual environment is missing: $VenvDir"
}

$env:VIRTUAL_ENV = $VenvDir
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:YOLO_CONFIG_DIR = Join-Path $ProjectRoot 'config'
$env:PATH = "$VenvScripts;$env:PATH"

Write-Host "Activated: $VenvDir"
Write-Host "Python:    $VenvScripts\python.exe"
Write-Host "YOLO cfg:  $env:YOLO_CONFIG_DIR"
