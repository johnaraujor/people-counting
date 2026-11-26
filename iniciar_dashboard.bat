@echo off
title EdgeVision AI - Dashboard
echo ========================================================
echo    EdgeVision AI - Visao Computacional & People Analytics
echo ========================================================
echo Iniciando servidor FastAPI local na porta 8000...
echo.
echo Abra no seu navegador: http://127.0.0.1:8000
echo Documentacao Swagger: http://127.0.0.1:8000/api/docs
echo.
start http://127.0.0.1:8000
.\.venv\Scripts\uvicorn.exe webapp:app --host 127.0.0.1 --port 8000 --app-dir src --reload
pause
