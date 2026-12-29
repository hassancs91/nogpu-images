# Prepares NoGPU Images in this folder, the first time it is started on a PC.
# It downloads uv (a small program that installs Python and packages), then Python and the
# packages named in requirements.txt. Everything goes inside this folder: .uv and .venv.
# Nothing is installed in Windows, and nothing outside this folder is changed.
# Exit code: 0 ready, 1 not ready (a plain message says what to do).

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'  # the download bar of old PowerShell makes downloads slow

$UvVersion = '0.13.13'
$UvSha256 = 'b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a'
$UvUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip"
$PythonVersion = '3.13.18'
$Modules = 'import openvino, numpy, PIL, tokenizers, psutil, huggingface_hub'

$Root = Split-Path -Parent $PSScriptRoot
$UvFolder = Join-Path $Root '.uv'
$Uv = Join-Path $UvFolder 'uv.exe'
$Venv = Join-Path $Root '.venv'
$Python = Join-Path $Venv 'Scripts\python.exe'
$Requirements = Join-Path $Root 'requirements.txt'
$Installed = Join-Path $Venv 'requirements-installed.txt'

$env:UV_NO_CONFIG = '1'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $UvFolder 'python'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:UV_LINK_MODE = 'copy'
$env:UV_NO_CACHE = '1'
$env:PYTHONPATH = ''
$env:PYTHONHOME = ''

function Stop-Setup([string[]]$Lines) {
    Write-Host ''
    foreach ($Line in $Lines) { Write-Host $Line }
    exit 1
}

function Test-Engine {
    # true when the app's Python starts and finds every package
    if (-not (Test-Path $Python)) { return $false }
    & $Python -c $Modules 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Invoke-Uv([string[]]$Arguments) {
    # uv writes its progress to the window; a failure stops the setup
    $ErrorActionPreference = 'Continue'
    & $Uv @Arguments
    if ($LASTEXITCODE -ne 0) { throw "uv $($Arguments[0]) failed" }
}

if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -and $env:PROCESSOR_ARCHITEW6432 -ne 'AMD64') {
    Stop-Setup 'NoGPU Images needs a 64-bit Intel or AMD PC with Windows 10 or 11.',
               'This PC is a different kind, so the app cannot run here.'
}

if ((Test-Path $Installed) -and
    ((Get-FileHash $Requirements).Hash -eq (Get-FileHash $Installed).Hash) -and (Test-Engine)) {
    exit 0
}

Write-Host 'Preparing NoGPU Images for this PC. The first time only: a few minutes.'
Write-Host 'It downloads Python and the packages (about 150 MB) into this folder.'
Write-Host ''
try {
    if (-not (Test-Path $Uv)) {
        New-Item -ItemType Directory -Force $UvFolder | Out-Null
        $Zip = Join-Path $UvFolder 'uv.zip'
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri $UvUrl -OutFile $Zip
        if ((Get-FileHash $Zip -Algorithm SHA256).Hash -ne $UvSha256) {
            Remove-Item $Zip -Force
            throw 'the downloaded uv file is not the expected one'
        }
        Expand-Archive -Path $Zip -DestinationPath $UvFolder -Force
        Remove-Item $Zip -Force
    }
    Invoke-Uv @('venv', '--python', $PythonVersion, '--clear', $Venv)
    Invoke-Uv @('pip', 'install', '--python', $Python, '--no-deps', '--require-hashes', '-r', $Requirements)
}
catch {
    Stop-Setup "The preparation did not finish: $($_.Exception.Message).",
               'Nothing was changed outside this folder. What to try:',
               '  1. Check the internet connection and start again.',
               '  2. Put this folder in a simple place, for example C:\nogpu-images, and start again.',
               '  3. If antivirus blocked or removed uv.exe or python.exe in this folder,',
               '     allow this folder and start again.'
}
if (-not (Test-Engine)) {
    Stop-Setup 'The engine could not be loaded on this PC.',
               'Install the "Microsoft Visual C++ Redistributable (x64)" from Microsoft:',
               '  https://aka.ms/vs/17/release/vc_redist.x64.exe',
               'then start again.'
}
Copy-Item $Requirements $Installed -Force
Write-Host ''
Write-Host 'Ready.'
exit 0
