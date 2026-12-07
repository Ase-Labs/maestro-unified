@echo off
rem ============================================================================
rem  START_MAESTRO_SERVER.bat - server-side launcher with TCP listener
rem  Run on the CPU-heavy machine (2x E5-2630 v2, 224 GB).
rem ============================================================================

cd /d "%~dp0"

rem Set the auth token here OR via environment before invoking this script.
rem Generate one with: python -c "import secrets; print(secrets.token_urlsafe(48))"
if not defined MAESTRO_TCP_AUTH_TOKEN (
    echo [start] WARNUNG: MAESTRO_TCP_AUTH_TOKEN ist nicht gesetzt.
    echo [start]          Setze ihn vor dem Start oder in config.server.json.
)

rem Tesla P4 - SM 6.1, llama.cpp does the job
set CUDA_VISIBLE_DEVICES=0,1
set MAESTRO_LLAMA_CPP_TENSOR_SPLIT=8,8
set MAESTRO_LLAMA_CPP_N_GPU_LAYERS=-1
set MAESTRO_LLAMA_CPP_CTX=4096
set MAESTRO_LLAMA_CPP_THREADS=20

maestro_unified_daemon.exe --config config.server.json --transport tcp --log-file Logs\daemon.log
