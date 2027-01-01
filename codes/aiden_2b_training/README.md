# Aiden 2B duplex-only thinker ? training and evaluation code

Unzip into `code/` (setup_venv.sh does this automatically).

- `benchmark_tools/`: thinker trainer (`duplex_thinker_s34_5090.py`), model/data
  pipeline (`duplex_thinker_s21_5090.py`, `s22`, `stream_contract_5090.py`),
  80 ms derived-corpus builder (`build_windows_80ms_5090.py`), free-running
  evaluator (`evaluate_sequential_80ms_5090.py`), and CV2 talker bridge/tools
  (`talker_cv2_*`, `talker_v2_trunk_5090.py`, `talker_contract.py`).
- `launchers/train_thinker_80ms_duplexonly_v2.sh`: example launch command.

Most CLI defaults in the scripts still reference the original pod paths
(`/workspace/...`); pass explicit `--windows`, `--model`, `--init-ckpt`,
`--out`, etc. The copies here honor `AIDEN_CACHE_DIR` / `AIDEN_BOOK_C` /
`AIDEN_COSYVOICE2_DIR` for shared data.
