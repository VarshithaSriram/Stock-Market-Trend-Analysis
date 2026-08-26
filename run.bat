@echo off
echo ========================================================
echo Starting Stock Market Trend Analyst Web Application...
echo ========================================================

:: Check if virtual environment exists
if not exist "venv\" (
    echo Creating Python virtual environment...
    python -m venv venv
)

:: Activate virtual environment
call venv\Scripts\activate.bat

:: Install dependencies
echo Checking dependencies...
pip install -r requirements.txt

:: Start Flask server
echo.
echo Launching server at http://127.0.0.1:5000 ...
python app.py
pause
