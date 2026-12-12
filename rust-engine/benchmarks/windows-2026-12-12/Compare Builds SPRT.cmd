@echo off
cd /d "%~dp0"
pwsh.exe -NoProfile -File "%~dp0Compare-Builds.ps1" %*
pause
