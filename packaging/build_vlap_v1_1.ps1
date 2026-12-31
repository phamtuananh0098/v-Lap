# Build v-Lap Windows Standalone (.exe) + Inno Setup Installer + SHA-256 Checksum Manifest
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$AppVersion = (& .\.venv\Scripts\python.exe -c "from core.version import APP_VERSION; print(APP_VERSION)").Trim()
if (-not $AppVersion) { $AppVersion = "1.2.0" }

Write-Host "=== [1/5] Building v-Lap V$AppVersion via PyInstaller ===" -ForegroundColor Cyan
.\.venv\Scripts\python.exe scripts\generate_icons.py
.\.venv\Scripts\pyinstaller.exe --noconfirm --clean packaging\vLap.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed with exit code $LASTEXITCODE" }

Write-Host "=== [2/5] Bundling FFmpeg + FFprobe into dist\v-Lap\bin ===" -ForegroundColor Cyan
$BinDir = Join-Path $Root "dist\v-Lap\bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$ff = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
$fp = (Get-Command ffprobe -ErrorAction SilentlyContinue).Source
if (-not $ff) {
    $wingetPkgs = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    $ff = (Get-ChildItem -Path $wingetPkgs -Recurse -Filter "ffmpeg.exe" -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
    $fp = (Get-ChildItem -Path $wingetPkgs -Recurse -Filter "ffprobe.exe" -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
}
if ($ff -and (Test-Path $ff)) {
    Copy-Item $ff (Join-Path $BinDir "ffmpeg.exe") -Force
    Write-Host "  Bundled ffmpeg.exe"
}
if ($fp -and (Test-Path $fp)) {
    Copy-Item $fp (Join-Path $BinDir "ffprobe.exe") -Force
    Write-Host "  Bundled ffprobe.exe"
}

Write-Host "=== [3/5] Smoke-Testing Packaged dist\v-Lap\v-Lap.exe ===" -ForegroundColor Cyan
$ExePath = Join-Path $Root "dist\v-Lap\v-Lap.exe"
if (-not (Test-Path $ExePath)) { throw "v-Lap.exe not found!" }
$proc = Start-Process -FilePath $ExePath -ArgumentList "--smoke-test" -Wait -PassThru -NoNewWindow
if ($proc.ExitCode -ne 0) { throw "Packaged v-Lap.exe smoke test failed with exit code $($proc.ExitCode)" }
Write-Host "  Smoke test passed (ExitCode 0)!" -ForegroundColor Green

Write-Host "=== [4/5] Building Windows Installer via Inno Setup 6 ===" -ForegroundColor Cyan
$Iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

$ReleaseDir = Join-Path $Root "release"
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null
Get-ChildItem -Path $ReleaseDir -Filter "v-Lap_V*_Setup_Windows_x64*" -File -ErrorAction SilentlyContinue | Remove-Item -Force

if ($Iscc) {
    & $Iscc (Join-Path $Root "packaging\installer_windows.iss")
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compile failed with exit code $LASTEXITCODE" }
    Write-Host "  Installer created in: $ReleaseDir" -ForegroundColor Green
} else {
    Write-Host "  ISCC.exe not found; skipped Inno Setup compile." -ForegroundColor Yellow
}

Write-Host "=== [5/5] Generating SHA-256 Checksum Manifest for Auto-Updater ===" -ForegroundColor Cyan
$ManifestPath = Join-Path $ReleaseDir "v-Lap_V${AppVersion}_Setup_Windows_x64.sha256"
$Lines = @()
Get-ChildItem -Path $ReleaseDir -Filter "v-Lap_V${AppVersion}_Setup_Windows_x64*" -File | Where-Object { $_.Extension -in @(".exe", ".bin") } | Sort-Object Name | ForEach-Object {
    $hash = (Get-FileHash -Path $_.FullName -Algorithm SHA256).Hash.ToLower()
    $Lines += "$hash  $($_.Name)"
}
if ($Lines.Count -gt 0) {
    [System.IO.File]::WriteAllLines($ManifestPath, $Lines)
    Write-Host "  SHA-256 manifest written: $ManifestPath" -ForegroundColor Green
}

Write-Host "=== Cleaning temporary build/ and dist/ folders to save ~4.6 GB ===" -ForegroundColor Cyan
Remove-Item -Path (Join-Path $Root "build") -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -Path (Join-Path $Root "dist") -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "=== BUILD_VLAP_DONE (v$AppVersion) ===" -ForegroundColor Green
