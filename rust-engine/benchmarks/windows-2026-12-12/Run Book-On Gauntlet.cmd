@echo off
cd /d "%~dp0"
pwsh.exe -NoProfile -File "%~dp0Run-Gauntlet-BookOn.ps1"
pause
