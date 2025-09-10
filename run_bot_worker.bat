@echo off
echo Lanzando el motor del bot...
call .\.venv\Scripts\activate.bat
python 05_bot_worker.py
pause