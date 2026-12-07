@echo off
rem ============================================================================
rem  build.bat - Maestro Unified Daemon PRO, MinGW-w64 build
rem ============================================================================
rem  Use this when CMake is unavailable. It auto-detects:
rem    - g++.exe (from PATH or %USERPROFILE%\MinGW\bin)
rem    - OpenBLAS (from OpenBLAS_ROOT env var or common install paths)
rem ============================================================================

setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul 2>&1
cd /d "%~dp0"

rem ---- Locate g++ -----------------------------------------------------------
set "GCC="
if exist "%USERPROFILE%\MinGW\bin\g++.exe" set "GCC=%USERPROFILE%\MinGW\bin\g++.exe"
if not defined GCC for /f "delims=" %%G in ('where g++.exe 2^>nul') do (
    if not defined GCC set "GCC=%%G"
)
if not defined GCC (
    echo [build] FEHLER: g++.exe nicht gefunden.
    echo [build] Erwartet %USERPROFILE%\MinGW\bin\g++.exe oder g++.exe im PATH.
    exit /b 1
)
echo [build] g++ = %GCC%

rem ---- Source presence check ------------------------------------------------
for %%F in (maestro_unified_daemon.cpp xxhash.h maestro_unified_proto.h ^
            thread_pool.hpp log_rotate.hpp json_mini.hpp cpu_kernels.hpp ^
            connection.hpp tcp_server.hpp tensor_cache.hpp autotune.hpp ^
            http_metrics.hpp) do (
    if not exist "%%F" (
        echo [build] FEHLER: %%F fehlt im aktuellen Ordner.
        exit /b 2
    )
)

rem ---- OpenBLAS detection ---------------------------------------------------
set "BLAS_INC="
set "BLAS_LIB="
set "BLAS_FLAGS="

set "BLAS_CANDIDATES=%OpenBLAS_ROOT%;C:\openblas;C:\Tools\OpenBLAS;C:\msys64\mingw64"
for %%R in (%BLAS_CANDIDATES%) do (
    if exist "%%~R\include\cblas.h" (
        set "BLAS_INC=-I%%~R\include"
        if exist "%%~R\lib\libopenblas.a"     set "BLAS_LIB=%%~R\lib\libopenblas.a"
        if not defined BLAS_LIB if exist "%%~R\lib\libopenblas.dll.a" set "BLAS_LIB=%%~R\lib\libopenblas.dll.a"
        goto :blas_found
    )
    if exist "%%~R\include\openblas\cblas.h" (
        set "BLAS_INC=-I%%~R\include\openblas"
        if exist "%%~R\lib\libopenblas.a"     set "BLAS_LIB=%%~R\lib\libopenblas.a"
        if not defined BLAS_LIB if exist "%%~R\lib\libopenblas.dll.a" set "BLAS_LIB=%%~R\lib\libopenblas.dll.a"
        goto :blas_found
    )
)

echo [build] OpenBLAS: nicht gefunden -> nutze multi-threaded Fallback
goto :compile

:blas_found
echo [build] OpenBLAS: %BLAS_LIB%
set "BLAS_FLAGS=-DHAS_CBLAS=1 %BLAS_INC%"

:compile
echo.
echo [build] === maestro_unified_daemon.exe ===

"%GCC%" -std=c++17 -Wall -Wextra -O2 -static -static-libgcc -static-libstdc++ ^
        %BLAS_FLAGS% ^
        "maestro_unified_daemon.cpp" ^
        -o "maestro_unified_daemon.exe" ^
        %BLAS_LIB% ^
        -ladvapi32 -lws2_32 -lbcrypt -lkernel32

if errorlevel 1 goto error

echo.
echo [build] OK
echo [build] Artefakt: %CD%\maestro_unified_daemon.exe
dir /b "maestro_unified_daemon.exe"
exit /b 0

:error
echo.
echo [build] FEHLGESCHLAGEN
exit /b 1
