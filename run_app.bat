@echo off
setlocal
cd /d "%~dp0"
echo ===============================================
echo        HYDROVOLT v1.5.1 - IRRIGACION FV
echo ===============================================
where py >nul 2>nul
if %errorlevel%==0 (
  py -m pip install -r requirements.txt
  if errorlevel 1 goto error
  py -m streamlit run app.py
) else (
  where python >nul 2>nul
  if errorlevel 1 goto no_python
  python -m pip install -r requirements.txt
  if errorlevel 1 goto error
  python -m streamlit run app.py
)
goto end
:no_python
echo No se encontro Python. Instala Python 3.10 o superior desde https://www.python.org/downloads/
pause
goto end
:error
echo Ocurrio un error instalando dependencias o iniciando la aplicacion.
pause
:end
endlocal
