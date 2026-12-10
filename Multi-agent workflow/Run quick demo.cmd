@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
python -B -X utf8 "tests/run_quick_validation.py" --open-result %*
if errorlevel 1 (
  echo Demo failed. See the output above.
  pause
  exit /b 1
)
echo Demo completed. See the saved output directory.
exit /b 0
