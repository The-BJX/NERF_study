@echo off
rem TrajViewer launcher: finds a Python that already has numpy + Pillow.
setlocal
set "HERE=%~dp0"
set "DSH_PY=%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
set "PYEXE="
set "PYARGS="

where py >nul 2>nul
if %errorlevel%==0 (
  py -3 -c "import numpy, PIL" >nul 2>nul
  if %errorlevel%==0 (
    set "PYEXE=py"
    set "PYARGS=-3"
  )
)
if not defined PYEXE (
  python -c "import numpy, PIL" >nul 2>nul
  if %errorlevel%==0 set "PYEXE=python"
)
if not defined PYEXE (
  if exist "%DSH_PY%" set "PYEXE=%DSH_PY%"
)
if not defined PYEXE (
  echo [TrajViewer] No Python with numpy and Pillow was found.
  echo              Run:  pip install numpy pillow
  pause
  exit /b 1
)

pushd "%HERE%"
"%PYEXE%" %PYARGS% -m trajviewer %*
set "CODE=%errorlevel%"
popd

if "%CODE%"=="2" (
  echo.
  echo Diagnosis: this capture has serious problems, see the report above.
)
exit /b %CODE%
