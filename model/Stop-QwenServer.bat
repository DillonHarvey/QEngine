@echo off
setlocal
wsl.exe -d Ubuntu-24.04 -u root --cd / --exec /usr/bin/python3 -B /mnt/c/Server/Qwen/dashboard/qengine_control.py stop
exit /b %errorlevel%
