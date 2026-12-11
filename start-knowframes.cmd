@echo off
setlocal
set "KF_URL=http://127.0.0.1:8000/"

if /i "%~1"=="--open-when-ready" goto wait_for_service
call :service_ready
if not errorlevel 1 goto open_browser

pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found at .venv\Scripts\python.exe.
    echo See the Environment section in STATUS.md for setup instructions.
    popd
    pause
    exit /b 1
)

start "" /b "%ComSpec%" /d /s /c ""%~f0" --open-when-ready"
".venv\Scripts\python.exe" -B -m knowframes serve
set "KF_EXIT=%errorlevel%"
popd
if not "%KF_EXIT%"=="0" (
    echo KnowFrames could not run. Review the error above.
    pause
)
exit /b %KF_EXIT%

:wait_for_service
for /l %%N in (1,1,20) do (
    call :service_ready
    if not errorlevel 1 goto open_browser
    timeout.exe /t 1 /nobreak >nul 2>&1
)
exit /b 1

:open_browser
start "" "%KF_URL%"
exit /b %errorlevel%

:service_ready
curl.exe --noproxy "*" --fail --silent --max-time 1 "%KF_URL%" | findstr.exe /l /c:"<title>KnowFrames" >nul
exit /b %errorlevel%
