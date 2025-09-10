@echo off
echo Lanzando el Dashboard de visualizacion...
call .\.venv\Scripts\activate.bat
streamlit run 06_dashboard.py
pause