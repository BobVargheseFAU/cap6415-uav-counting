@echo off
rem One command for the whole pipeline, made for the final day.
rem
rem It looks for the released test images, runs every step, checks the result
rem and writes final_submission.csv. It stops at the first step that fails.
rem
rem It is safe to run before the release too. It then works as a rehearsal:
rem every step runs, but no final file is written.
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo The Python environment is missing. Run setup_env.cmd first.
    exit /b 1
)

echo.
echo === 1 of 7: look for the released test images ===
"%PY%" scripts\final_day.py prepare || goto :failed

echo.
echo === 2 of 7: folds ===
"%PY%" scripts\make_folds.py || goto :failed

echo.
echo === 3 of 7: detector, on images without saved boxes, at three sizes ===
"%PY%" scripts\detect.py --imgsz 1920 2880 3840 || goto :failed

echo.
echo === 4 of 7: step 4, gradient boosting ===
"%PY%" scripts\count.py || goto :failed

echo.
echo === 5 of 7: step 5, box weights ===
"%PY%" scripts\boxweights.py || goto :failed

echo.
echo === 6 of 7: step 6, average of the two ===
"%PY%" scripts\blend.py || goto :failed

echo.
echo === 7 of 7: check the result ===
"%PY%" scripts\final_day.py finish || goto :failed

exit /b 0

:failed
echo.
echo STOPPED: the step above failed, and nothing after it was run.
echo Copy everything above and send it to Claude.
exit /b 1
