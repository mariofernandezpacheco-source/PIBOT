@echo off
REM --- Lanzador para la App de Validacion de Backtests ---

echo Lanzando el Validador de Backtests...
echo.

REM 1. Cambia a la carpeta del proyecto
cd /d "C:\Users\Mario\PycharmProjects\BOTRADING"

REM 2. Activa el entorno virtual
REM Cambia "venv" si tu carpeta de entorno virtual tiene otro nombre
call .\.venv\Scripts\activate.bat

echo Entorno virtual activado. Lanzando Streamlit...
echo.

REM 3. Lanza la aplicacion de Streamlit
streamlit run 03_backtest_validator_app.py

REM 4. Mantiene la ventana abierta al cerrar para ver posibles errores
pause