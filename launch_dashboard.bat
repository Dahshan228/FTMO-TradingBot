@echo off
REM Double-click to start the FTMO Trading Bot dashboard.
REM The dashboard is the only control surface you need — it can start and
REM stop the bot, trigger retrains, refresh the baseline, etc. No other
REM scripts need to be run manually.

cd /d "%~dp0"

echo.
echo ============================================================
echo FTMO Trading Bot Dashboard
echo ============================================================
echo.
echo Opening dashboard at http://localhost:8501
echo Close this window to stop the dashboard.
echo (The bot itself runs in its own process and will keep trading
echo  in the background if started via the dashboard.)
echo.

streamlit run src\broker\dashboard.py

REM Keep the window open if streamlit errored out so the message is visible.
if errorlevel 1 (
  echo.
  echo Dashboard exited with an error. Check the output above.
  pause
)
