@echo off
rem ============================================================================
rem  START_MAESTRO_DAEMON.bat - workstation launcher
rem ============================================================================

cd /d "%~dp0"

rem Multi-GPU split for two RTX 6000s (24 GB each)
set CUDA_VISIBLE_DEVICES=0,1
set MAESTRO_PREFER_LLAMA_CPP=1
set MAESTRO_LLAMA_CPP_TENSOR_SPLIT=24,24
set MAESTRO_LLAMA_CPP_N_GPU_LAYERS=-1
set MAESTRO_LLAMA_CPP_MAIN_GPU=0
set MAESTRO_LLAMA_CPP_CTX=8192
set MAESTRO_LLAMA_CPP_THREADS=16
set MAESTRO_LLAMA_CPP_VERBOSE=0
set MAESTRO_LLAMA_CPP_TEMPERATURE=0.7
set MAESTRO_LLAMA_CPP_TOP_P=0.9
set MAESTRO_LLAMA_CPP_PROMPT_CACHE=1

maestro_unified_daemon.exe --config config.json --log-file Logs\daemon.log
