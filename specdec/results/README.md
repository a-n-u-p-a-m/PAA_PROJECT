# Unified Results Directory (`specdec/results/`)

All experimental sweeps, validated CLEAR profiles, analysis outputs, and archived legacy artifacts for **Team 09 (`PAA_PROJECT`)** are consolidated in this single directory.

## Active Validated Results (Top Level)
- **Hardened CLEAR Libraries (Tesla T4, Session 1):**
  - `clear-t4-3b-nf4.json` (375 keys, draft FP16 + target NF4, 1,395/1,395 bit-exact replays)
  - `clear-t4-3b-fp16-target.json` (307 keys, target FP16, 1,395/1,395 bit-exact replays)
  - `clear-3b-nf4-quick*.json` (2-process repeatability check, 0.1–9.2% spread)
- **Tesla T4 Sweeps & Paired / Cross-Task Analysis:**
  - `3b-nf4.json`, `3b-fp16.json` (GSM8K `n=256`, `K=1..8`) + `mvp-{nf4,fp16}-256p-*`
  - `mvp-{nf4,fp16}-paired-*` (same-session paired T4 validation)
  - `t4-3b-nf4-humaneval64.json` + `mvp-t4-humaneval64-*` (Session 2, zero-shot CLEAR `|ΔK|=0`)
  - `t4-3b-nf4-cnndm64.json` + `mvp-t4-cnndm64-*` (Session 2, zero-shot CLEAR `|ΔK|=0`)
  - `t4-3b-nf4-k9to16-scout64.json` + `mvp-t4-nf4-k9to16-scout64-*` (Session 2, full T4 NF4 `K=1..16` bracket)
  - `3b-fp16-k9to16-scout.json` (T4 FP16 `K=9..16` bracket)
  - `t4-3b-nf4-gsm8k-dyga64.json` + `mvp-t4-dyga64-*` (Session 2, acceptance-only DYGA ablation)
- **NVIDIA A16 Sweeps (Strictly Separated From T4):**
  - `humaneval-{nf4,fp16}.json` (`n=164`), `cnndm-{nf4,fp16}.json` (`n=256`), `3b-{nf4,fp16}-k9to16.json` (`n=256`), `7b-nf4.json` (`n=64`)

## Consolidated Legacy & Diagnostic Subfolders
- `legacy-clear-results/` — Pre-hardening CLEAR runs and A16 gate-failed diagnostic logs
- `legacy-gpu-result/` — Early RTX Pro raw archives (`rtxpro-20261017-*.tar.gz`)
- `archive-stale/` — Archived pre-fix CSVs and logs
- `clear-diagnosis/` — Replay & gate diagnostic text logs
