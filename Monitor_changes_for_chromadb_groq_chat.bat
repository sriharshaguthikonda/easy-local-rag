@echo off
setlocal

set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"
set "MONITOR_SCRIPT=%~dp0monitor_file_changes_update_chromaDB.py"

if not defined EASY_RAG_MONITOR_DIR set "EASY_RAG_MONITOR_DIR=%USERPROFILE%\Google Drive"

set "ANONYMIZED_TELEMETRY=false"
set "PYTHONDONTWRITEBYTECODE=1"

"%VENV_PYTHON%" "%MONITOR_SCRIPT%" --live-sync
set "EXIT_CODE=%ERRORLEVEL%"

endlocal & exit /b %EXIT_CODE%
