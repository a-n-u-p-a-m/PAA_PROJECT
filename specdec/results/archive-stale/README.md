# Archived Stale / Contaminated Files (Dec 1 Audit)

Do not quote numbers from these files in the final report or slides:

- `results/clear-validated-curve.csv` — accidentally merged `3b-fp16.json` + `3b-nf4.json` (`n=512`) before composing NF4 CLEAR costs.
- `results/fp16-k1to16-curve-final.csv`, `results/nf4-k1to16-curve-final.csv` — concatenated Tesla T4 (`K=1-8`) and NVIDIA A16 (`K=9-16`), and subtracted T4's `idle_watts` from A16's runs.
- `results/nf4.csv` — pre-dtype-fix NF4 sweep (`bf16 lm_head`, 16.0 tok/s, K*=8), superseded by `results/3b-nf4.json`.
- `clear-nf4/{clear-full.log,clear-analysis.txt,clear-curve.csv}` — pre-dtype-fix Nov 9 CLEAR outputs that did not match the Nov 17 `clear-qwen2.5-3b-nf4.json` in the same folder.
