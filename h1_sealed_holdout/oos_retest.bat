@echo off
REM ============================================================
REM  OOS RE-TEST of btcusd_final on FRESH data (faithful, zero skew)
REM ------------------------------------------------------------
REM  This does NOT re-implement anything. It runs btcusd_final's OWN
REM  pipeline (fetch -> phase1..5 -> gates) on data up to *right now*,
REM  which is exactly one more out-of-sample walk-forward read on bars
REM  the current models were never fitted on.
REM
REM  Requirements: MT5 terminal open + logged in + AutoTrading green,
REM  and btcusd_final's deps installed (see its RUNBOOK section 1).
REM
REM  Run from h1_sealed_holdout :   .\oos_retest.bat
REM ============================================================
setlocal
set FINAL=multi_book_system
if not exist "%FINAL%\live_brain.py" ( echo [ERROR] %FINAL% not found. & exit /b 1 )

echo.
echo === Running ONE btcusd_final cycle on fresh MT5 data (fetch -> phase1..5 -> gates) ===
echo This retrains on the newest window and judges on its walk-forward segment.
echo Expect 1.5-3 hours. It publishes nothing unless a book clears the live gates.
echo.
pushd "%FINAL%"
python live_brain.py --once --budget conservative
set RC=%ERRORLEVEL%
echo.
echo === What it decided ===
if exist live\current.json ( type live\current.json ) else ( echo no live\current.json  -- NO BOOK PASSED THE GATES this cycle. )
echo.
echo === Latest bundle gate detail (medium/swing/intraday) ===
powershell -NoProfile -Command ^
  "$d=Get-ChildItem live\bundles -Directory | Sort-Object Name | Select-Object -Last 1; if($d){ Get-Content (Join-Path $d.FullName 'manifest.json') | Out-Host } else { 'no bundle produced' }"
popd

echo.
echo ============================================================
echo  Interpretation lives in  btcusd_futures\OOS_RETEST_FINDINGS.md
echo  A single cycle adds ~3-4 medium trades/week of fresh OOS evidence.
echo  One cycle CANNOT confirm an edge -- see the findings note.
echo ============================================================
endlocal
