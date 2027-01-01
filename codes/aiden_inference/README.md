# Aiden fresh server inference code (2B 80 ms profile)

`duplex/live_5090/server.py --engine native` launches `stream_worker_2b.py` with
the uploaded 2B Qwen3.5-2B 80 ms duplex-only thinker and the uploaded 2B
PrimeCV2BridgeV3 talker bridge. The web server frontend (`page.html`,
`native_stream.py`, `harness.py`, `voice_worker.py`) and the original 4B 160 ms
`stream_worker.py` remain in the archive for reference.

Layout after extraction into `code/aiden_inference/`:
- `duplex/live_5090/` ? server, native_stream, stream_worker.py (4B), stream_worker_2b.py (2B 80 ms), voice_worker, page, tests
- `benchmark_tools/` ? thinker/bridge modules imported by the workers
- `vendor/cosyvoice_src/` ? vendored CosyVoice2 Python source (weights downloaded separately)
- `vendor/personaplex/` ? vendored PersonaPlex/Moshi Mimi loader source

Path/filename overrides (see `run_server.sh`): `AIDEN_DUPLEX_CKPT`,
`AIDEN_BRIDGE_CKPT`, `AIDEN_WORKER_MODEL`, `AIDEN_WORKER_TOK_TABLE`,
`AIDEN_PREFIX_NPY`, `AIDEN_COSYVOICE2_DIR`, `AIDEN_MIMI_CKPT`,
`AIDEN_MOONSHINE_MODEL`, `AIDEN_BOOK_C`, `AIDEN_CACHE_DIR`.
