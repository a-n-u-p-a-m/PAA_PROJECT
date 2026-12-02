# Archived Stale / Contaminated Files (Do Not Quote)

These files are kept for audit provenance only. Do not quote numbers from them in reports or slides:

- `results/clear-validated-curve.csv` — accidentally merged `3b-fp16.json` + `3b-nf4.json` (`n=512`) before composing NF4 CLEAR costs (caught and now blocked automatically by `analyze.py`).
- `results/fp16-k1to16-curve-final.csv`, `results/nf4-k1to16-curve-final.csv` — concatenated Tesla T4 (`K=1–8`) and NVIDIA A16 (`K=9–16`), and subtracted T4's `idle_watts` from A16's runs (now blocked by `analyze.py`).
- `results/nf4.csv` — pre-dtype-fix NF4 sweep (`bf16 lm_head`, 16.0 tok/s, $K^*=8$), superseded by `../3b-nf4.json` (`--nf4-unquantized-dtype compute`).
- `clear-nf4/{clear-full.log,clear-analysis.txt,clear-curve.csv}` — pre-dtype-fix Nov 9 CLEAR outputs superseded by the validated Session 1 T4 CLEAR library (`../clear-t4-3b-nf4.json`).
- `session1-sweep-fp16-nov11.tar.gz` — Nov 11 preliminary FP16 sweep archive superseded by the final validated `../3b-fp16.json` and `../t4-paired-3b-fp16-gsm8k.json` runs.
