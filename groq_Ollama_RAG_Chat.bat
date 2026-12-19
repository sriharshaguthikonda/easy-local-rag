@echo off
setlocal
cd /d "%~dp0"
"%~dp0easyrag\Scripts\python.exe" "%~dp0groq_lama_chromadb_RAG_ETTS.py"
set "chat_exit=%errorlevel%"
if not "%chat_exit%"=="0" pause
exit /b %chat_exit%

