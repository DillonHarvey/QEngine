@echo off
setlocal
pwsh.exe -NoLogo -NoProfile -NonInteractive -File "%~dp0Start-QwenServer.ps1"
exit /b %errorlevel%
