@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\lancer_okapi.ps1" %*
if errorlevel 1 pause
