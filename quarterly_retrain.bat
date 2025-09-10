@echo off
REM --- SCRIPT ORQUESTADOR PARA LA RE-EVALUACIÓN TRIMESTRAL DE LA ESTRATEGIA ---

REM --- --- --- --- --- --- --- --- --- ---
REM --- CONFIGURACIÓN ---
REM --- --- --- --- --- --- --- --- --- ---
set FULL_TICKERS_LIST="04_config\sp500_tickers.txt"
set ROBUST_TICKERS_CSV="tickers_mas_robustos.csv"
set ROBUST_TICKERS_TXT="04_config\top_100_robustos.txt"
REM --- --- --- --- --- --- --- --- --- ---

echo.
echo =================================================================
echo  INICIANDO PROCESO DE RE-EVALUACION Y OPTIMIZACION TRIMESTRAL
echo =================================================================
echo.

REM --- PASO 1: Activar Entorno Virtual ---
echo [PASO 1 de 5] Activando entorno virtual...
call .\venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: No se pudo activar el entorno virtual.
    goto :eof
)
echo Entorno activado.
echo.

REM --- PASO 2: Ejecutar optimizador sobre TODOS los tickers para encontrar los más robustos ---
echo [PASO 2 de 5] Ejecutando optimizacion sobre la lista completa de tickers...
echo Esto puede tardar muchas horas.
python 02c_strategy_optimizer.py --tickers_file %FULL_TICKERS_LIST%
if errorlevel 1 (
    echo ERROR: Fallo en la optimizacion masiva.
    goto :eof
)
echo Optimizacion masiva completada.
echo.

REM --- PASO 3: Archivar la lista antigua de tickers robustos ---
echo [PASO 3 de 5] Archivando la lista de tickers robustos anterior...
if exist %ROBUST_TICKERS_TXT% (
    REM Crear un timestamp para el nombre del fichero, ej: 2025_08_07
    set TIMESTAMP=%date:~-4%_%date:~-7,2%_%date:~-10,2%
    ren %ROBUST_TICKERS_TXT% top_100_robustos_archive_%TIMESTAMP%.txt
    echo Lista anterior guardada como top_100_robustos_archive_%TIMESTAMP%.txt
) else (
    echo No existe una lista anterior que archivar.
)
echo.

REM --- PASO 4: Crear la nueva lista de tickers robustos a partir del CSV ---
echo [PASO 4 de 5] Creando la nueva lista de tickers robustos...
python utils/file_utils.py %ROBUST_TICKERS_CSV% %ROBUST_TICKERS_TXT%
if errorlevel 1 (
    echo ERROR: No se pudo crear el fichero .txt de tickers robustos.
    goto :eof
)
echo.

REM --- PASO 5: (Opcional) Re-ejecutar el optimizador solo en los tickers robustos para afinar parámetros ---
echo [PASO 5 de 5] Re-ejecutando optimizacion sobre la nueva lista de tickers robustos...
python 02c_strategy_optimizer.py --tickers_file %ROBUST_TICKERS_TXT%
if errorlevel 1 (
    echo ERROR: Fallo en la optimizacion de refinamiento.
    goto :eof
)
echo Proceso de refinamiento completado.
echo.
echo =================================================================
echo  PROCESO DE RE-EVALUACION COMPLETADO CON EXITO
echo =================================================================
echo.

pause
:eof