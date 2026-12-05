@echo off
title Qwen4-35B-A3B (Strata 0.2.14 q4_lite, 128K, MTP)
rem Serves an OpenAI-compatible API at http://127.0.0.1:8080/v1 (also /v1/messages). Close this window to stop it.
rem Other contexts: copy the config and change --max-context (70K = 71680, 256K = 262144, 512K = 524288).
rem 900K needs "--kv", "q4_0" (4-bit KV) on 32 GB RAM; 1M does not fit 32 GB. Close other apps for 512K+.
set PYTHONNOUSERSITE=1
cd /d C:\path\to\Strata-0.2.14-qwen4
python serve\server.py --engine strata --config C:\path\to\configs\qwen4-128k-mtp.json --host 127.0.0.1 --port 8080
pause
