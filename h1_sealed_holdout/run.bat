@echo off
REM ============================================================
REM  BTCUSD 7-Phase Strategy -- run all phases in order
REM  Usage:   run.bat                  (MetaTrader 5 data, 1h -- needs MT5 running)
REM           run.bat --source binance (fallback: free, no broker)
REM           run.bat --synthetic      (offline smoke test)
REM  Any args you pass are forwarded to Phase 1 only
REM  (e.g.  run.bat --symbol BTCUSD.a --interval 4h --start 2022-01-01 )
REM ============================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM --- pick a Python launcher ---
REM Prefer "python": inside an activated venv it resolves to the venv interpreter.
REM The "py" launcher ignores an active venv, so only use it if python is absent.
set PY=python
where python >nul 2>nul || set PY=py
echo Using interpreter:
%PY% -c "import sys; print(sys.executable)"

echo.
echo === Checking core dependencies ===
%PY% -c "import numpy,pandas,sklearn,scipy,matplotlib" 2>nul
if errorlevel 1 (
    echo Installing required packages...
    %PY% -m pip install numpy pandas scikit-learn scipy matplotlib
    if errorlevel 1 ( echo [ERROR] pip install failed. & exit /b 1 )
)

echo.
echo === Phase 1: data ingestion ^& audit ===
%PY% phase1_data.py %*
if errorlevel 1 ( echo [ERROR] Phase 1 failed. & exit /b 1 )

echo.
echo === Phase 2: features ^& EDA ===
%PY% phase2_features.py
if errorlevel 1 ( echo [ERROR] Phase 2 failed. & exit /b 1 )

echo.
echo === Phase 3: targets ^& splits ===
%PY% phase3_targets.py
if errorlevel 1 ( echo [ERROR] Phase 3 failed. & exit /b 1 )

echo.
echo === Phase 4: baselines ^& backtest engine ===
%PY% phase4_baseline.py
if errorlevel 1 ( echo [ERROR] Phase 4 failed. & exit /b 1 )

echo.
echo === Phase 5: model tournament ===
%PY% phase5_models.py
if errorlevel 1 ( echo [ERROR] Phase 5 failed. & exit /b 1 )

echo.
echo === Phase 6: walk-forward ^& regimes ===
%PY% phase6_walkforward.py
if errorlevel 1 ( echo [ERROR] Phase 6 failed. & exit /b 1 )

echo.
echo === Phase 7: risk, robustness ^& sealed holdout ===
%PY% phase7_report.py
if errorlevel 1 ( echo [ERROR] Phase 7 failed. & exit /b 1 )

echo.
echo ============================================================
echo  ALL PHASES COMPLETE.
echo  See phase7_report\final_report.md for the verdict.
echo ============================================================
endlocal
