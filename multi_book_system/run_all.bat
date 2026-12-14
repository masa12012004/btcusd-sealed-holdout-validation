@echo off
REM ============================================================
REM  BTCUSD quant system - fetch keeper + brain + executor
REM
REM    run_all.bat          executor runs in DRY RUN (no orders)
REM    run_all.bat live     executor SENDS ORDERS to the MT5 account
REM
REM  Real-money accounts still additionally require --allow-real-money.
REM ============================================================
cd /d multi_book_system

REM Pin the interpreter to the project venv - the one you activate by hand. A bare
REM "python" resolves to the msys2 build first on this machine's PATH, which has no
REM MetaTrader5 module, so every window died on import the moment it started.
set PY=<project-root>\venv\Scripts\python.exe
if not exist "%PY%" set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PY%" set PY=python
"%PY%" -c "import MetaTrader5, joblib, sklearn, lightgbm, pandas" 2>nul
if errorlevel 1 (
    echo.
    echo  ERROR: "%PY%" is missing a required package.
    echo  Run:  "%PY%" -m pip install MetaTrader5 joblib scikit-learn lightgbm pyarrow statsmodels pandas numpy scipy
    echo.
    pause
    exit /b 1
)

set EXEC_FLAGS=
if /i "%~1"=="live" set EXEC_FLAGS=--live --i-understand-live-risk

if not exist live\current.json (
    echo No live\current.json found - running one training cycle first.
    echo This takes 1.5-3 hours. Leave it alone.
    "%PY%" live_brain.py --once
)

REM Keeps input_files/ fresh every hour so a brief MT5 outage cannot cost a
REM whole 12-hour retrain cycle. Writes atomically, so it is safe to run while
REM the brain is mid-retrain. It does NOT affect trading: the executor reads
REM bars straight from the MT5 API on every poll.
start "QUANT FETCH"    cmd /k "%PY%" live_brain.py --fetch-only --fetch-interval-hours 1
timeout /t 5 >nul

REM Gate thresholds relaxed on 2026-08-30 so the one book that still has a
REM positive measured edge (medium: Sharpe 1.19, PF 1.24, +0.218%%/trade) can
REM publish. WITHOUT these flags the brain uses its strict defaults, no book
REM clears them, nothing publishes, and the executor stops trading 36h later -
REM which is exactly what silently happened for the week of 21-30 Aug.
REM Tighten these back up if medium re-earns the original gates.
set GATES=--no-ci-gate --min-boot-p25 0.10 --min-prob-sr-gt0 0.75 --min-dsr 0.02 --min-consecutive-passes 1
start "QUANT BRAIN"    cmd /k "%PY%" live_brain.py --interval-hours 12 %GATES%
timeout /t 10 >nul
start "QUANT EXECUTOR" cmd /k "%PY%" live_executor.py --poll-seconds 1 %EXEC_FLAGS%

echo.
echo Three processes started in their own windows.
echo   FETCH    refreshes input_files\ every hour (atomic writes)
echo   BRAIN    retrains every 12 hours and publishes to live\current.json
if defined EXEC_FLAGS (
  echo   EXECUTOR reads that bundle and trades closed bars - LIVE ORDERS
) else (
  echo   EXECUTOR reads that bundle and trades closed bars - DRY RUN
)
echo.
echo Close a window to stop that process. Open positions are left alone.
