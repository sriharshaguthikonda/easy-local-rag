@echo off
setlocal
cd /d "%~dp0"
"%~dp0easyrag\Scripts\python.exe" "%~dp0groq_lama_chromadb_RAG_ETTS.py"
if errorlevel 1 pause

