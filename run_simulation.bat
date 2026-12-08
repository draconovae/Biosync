@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
set PYTHONPATH=src
pytest tests\ -v || exit /b 1
python scripts\simulate_closed_loop.py || exit /b 1
python scripts\export_tables.py || exit /b 1
echo BioSync simulation and table export finished.
pause