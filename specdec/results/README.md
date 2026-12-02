# Unified Results Directory (`specdec/results/`)

All **16 lossless sweeps (`20,712` verified generations)**, **682 calibrated Tesla T4 CLEAR keys (`2,790` bit-exact replays)**, validated analysis CSVs/reports, and archived legacy artifacts for **Team 09 (`PAA_PROJECT`)** are consolidated in this single directory.

> **Hardware discipline:** Tesla T4 (70 W TDP, CC 7.5) and NVIDIA A16 (62.5 W TDP, CC 8.6) sweeps are strictly separated and must never be merged onto one energy axis (`analyze.py` enforces this automatically).

---

## Active Validated Results (Top Level)

### Hardened CLEAR Libraries (Tesla T4, Session 1)
- `clear-t4-3b-nf4.json` — `375` keys (FP16 draft + NF4 target, `1,395/1,395` bit-exact replays, `100% < 10%` RSD, `0` part>whole)
- `clear-t4-3b-fp16-target.json` — `307` keys (FP16 target, `1,395/1,395` bit-exact replays, `100% < 10%` RSD, `0` part>whole)
- `clear-3b-nf4-quick.json`, `clear-3b-nf4-quick-pass2.json` — 2-process cross-process repeatability check (`0.1–9.2%` spread)
- `env.json`, `env-final.json`, `selftest.txt`, `test-clear.log`, `test-lossless.log` — probe & unit-test logs

### Tesla T4 Sweeps & Validated Analysis Outputs (9 Sweeps)
- `3b-nf4.json`, `3b-fp16.json` — GSM8K `n=256`, `K=1..8 + AR` (`mvp-{nf4,fp16}-256p-{analysis.txt,curve.csv,validation.csv,waste.csv}`)
- `t4-paired-3b-nf4-gsm8k.json` (`n=64`), `t4-paired-3b-fp16-gsm8k.json` (`n=32`) — same-session paired validation (`mvp-{nf4,fp16}-paired-*`)
- `t4-3b-nf4-humaneval64.json` (`n=64`) — Session 2 zero-shot CLEAR validation (`|ΔK|=0`, `5=5`) + `mvp-t4-humaneval64-*`
- `t4-3b-nf4-cnndm64.json` (`n=64`) — Session 2 zero-shot CLEAR validation (`|ΔK|=0`, `1=1`) + `mvp-t4-cnndm64-*`
- `t4-3b-nf4-k9to16-scout64.json` (`n=64`) — Session 2 full T4 NF4 `K=9..16` bracket + `mvp-t4-nf4-k9to16-scout64-*`
- `3b-fp16-k9to16-scout.json` (`n=32`) — T4 FP16 `K=9..16` bracket
- `t4-3b-nf4-gsm8k-dyga64.json` (`n=64`) — Session 2 acceptance-only `DYGA-{1,4,20}` ablation + `mvp-t4-dyga64-*`

### NVIDIA A16 Sweeps (7 Sweeps — Strictly Separated From T4)
- `humaneval-nf4.json`, `humaneval-fp16.json` (`n=164`, `K=1..8 + AR`) + `humaneval-{nf4,fp16}-curve.csv`
- `cnndm-nf4.json`, `cnndm-fp16.json` (`n=256`, `K=1..8 + AR`) + `cnndm-{nf4,fp16}-curve.csv`
- `3b-nf4-k9to16.json`, `3b-fp16-k9to16.json` (`n=256`, `K=9..16`)
- `7b-nf4.json` (`n=64`, `Qwen2.5-7B ← 0.5B` NF4 target-size scaling)

---

## Consolidated Legacy & Diagnostic Subfolders (Do Not Quote as Active Results)

- [`legacy-clear-results/`](legacy-clear-results/a16-gate-failed/README.md) — Pre-hardening T4 CLEAR runs (`fp16/`, `nf4/`) and NVIDIA A16 gate-failed CLEAR runs (`a16-gate-failed/`)
- `legacy-gpu-result/` — Early RTX Pro raw archives (`rtxpro-20261017-*.tar.gz`)
- [`archive-stale/`](archive-stale/README.md) — Archived pre-fix CSVs/logs and Nov 11 pre-revision FP16 archive (`session1-sweep-fp16-nov11.tar.gz`)
- `clear-diagnosis/` — Replay kernel & gate diagnostic text logs (`diag-{fp16,nf4}.txt`, `gate-{fp16,nf4}.txt`)
