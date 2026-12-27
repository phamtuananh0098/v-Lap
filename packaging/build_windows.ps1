# Build standalone Windows app (dist\VideoPickLab\VideoPickLab.exe)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Khong tim thay .venv. Hay cai dat moi truong truoc."
}

.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\pyinstaller.exe `
    --noconfirm `
    --windowed `
    --name "VideoPickLab" `
    --collect-all open_clip `
    --collect-all mediapipe `
    main.py

Write-Host "Build thanh cong: dist\VideoPickLab\VideoPickLab.exe" -ForegroundColor Green
