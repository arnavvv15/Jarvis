@echo off
cd /d "%~dp0"
echo Setting up Jarvis. This downloads about 5 GB in total, mostly the local AI model.
echo.

set PY=py -3
%PY% --version >nul 2>&1
if errorlevel 1 set PY=python
%PY% --version >nul 2>&1
if errorlevel 1 goto nopython

if not exist venv %PY% -m venv venv
if errorlevel 1 goto failed
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install faster-whisper sounddevice numpy requests pywin32 pillow spotipy pywebview kokoro-onnx
if errorlevel 1 goto failed

set OLLAMA=ollama
where ollama >nul 2>&1
if not errorlevel 1 goto model
set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if exist "%OLLAMA%" goto model
winget install --id Ollama.Ollama -e
if not exist "%OLLAMA%" goto noollama

:model
"%OLLAMA%" pull qwen3-vl:4b-instruct
if errorlevel 1 goto noollama

if not exist config.json venv\Scripts\python.exe -c "import jarvis; jarvis.load_config()"
echo.
echo To use Gemini, paste your key between the quotes after gemini_api_key, then save.
start notepad config.json
echo All done. Double-click start.bat to run Jarvis.
pause
exit /b 0

:nopython
echo Python isn't installed. Get it from python.org, then run this again.
pause
exit /b 1

:noollama
echo Ollama isn't ready. Install it from ollama.com, open it once, then run this again.
pause
exit /b 1

:failed
echo Something went wrong above. Copy the last few lines and send them to Claude.
pause
exit /b 1
