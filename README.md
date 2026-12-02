# Where Do the Joules Go in Speculative Decoding?

**Component-Level Energy Profiling of Speculative Decoding on Consumer & Datacenter GPUs**  
*Team 09 — Programming AI Accelerators (PAA), IIIT Hyderabad*  
Anupam Dwivedi (`2025201032`) · Ankit Kumar (`2025201022`) · Kanishk Kumar (`2025201035`)

---

## Overview

Speculative decoding accelerates autoregressive LLM inference by drafting $K$ tokens with a small draft model (`Qwen2.5-0.5B-Instruct`) and verifying all $K+1$ positions in a single parallel pass of the target model (`Qwen2.5-3B-Instruct` or `Qwen2.5-7B-Instruct`), preserving **100% lossless** greedy output. Prior benchmarks measure only coarse model-level energy (e.g., CodeCarbon at 1 s cadence), leaving open *which hardware kernels burn the joules*, *how much energy is lost to rejected drafts*, and *why latency-optimal and energy-optimal draft lengths diverge*.

This repository implements a lossless speculative decoding engine (`COGA-K` and `DYGA`), coarse NVML phase metering, and a **Hardened CLEAR** (Component-Level Energy Assessment via Repetitions) profiling framework under the fixed protocol of Dutta et al. (*Findings of EACL 2026*, [arXiv:2602.09113](https://arxiv.org/abs/2602.09113)).

Across **16 lossless sweeps (`20,712` verified generations)** on NVIDIA Tesla T4 and NVIDIA A16 plus **682 calibrated T4 CLEAR component keys (`2,790` bit-exact replays)**, we establish six core findings:

1. **Hardened CLEAR Predicts Wall-Energy Optima (`6/6` Wall $K^*$ Pass, `5/6` Exact):**
   Hardening CLEAR with non-nested leaf-only CUDA-event in-pass anchoring, pre-load cold `idle_watts`, 1.5 s thermal settling, tick-aligned NVML sampling, and an automated quality gate (`100% < 10%` RSD, `0` part>whole violations, `+3.0–3.5%` overhead) accurately predicts the wall-energy optimal draft length $K^*$ across GSM8K NF4/FP16 (`5=5`), paired FP16 (`5=5`), paired NF4 (`6 vs 5`), and **zero-shot cross-task** T4 sweeps on HumanEval (`5=5`) and CNN/DM (`1=1`) without re-profiling CLEAR.
2. **Hardware Measurement Artifacts Exposed (`101 ms` NVML Smearing & `~100–130 ms` DVFS Decay):**
   Coarse NVML reports an impossible **`92.9 W`** for FP16 `K=1` drafting on a 70 W T4 because verify (`67.0 W`) smears across the 101 ms sensor cadence into short draft windows (true steady-state draft = `35.6 W`). Conversely, steady-state CLEAR misses dynamic-energy $K^*$ by `|ΔK|=2–3` because real T4 speculative runs exhibit `~100–130 ms` DVFS power decay (`70.4 → 62.1 W` at `K=1..3`, settling to `51.3 → 46.2 W` at `K ≥ 4`).
3. **The Quantization Flip & `0.5B` Draft-Only Floor:**
   On Tesla T4 (GSM8K `n=256`), NF4 beats FP16 by **−17%** wall energy in autoregressive decoding (`3,242` vs `3,890 mJ/tok`), but under speculative decoding at `K=5`, **FP16 flips and wins by −11% wall (`2,181` vs `2,452 mJ/tok`; −16% same-session paired) and −23% dynamic (`860` vs `1,118 mJ/tok`)**. Root cause: bitsandbytes switches at `q = K+1 ≥ 2` from `gemv_4bit` (`40 W`, `2,820 mJ`) to `dequant_4bit + cuBLAS GEMM` (`68 W`, `4,450 mJ`), whereas FP16 verify stays flat (`67 W`, `3,150 mJ`, −29%). Against a CLEAR-inferred **`0.5B` Draft-Only Floor** (`1,237 mJ/tok` wall, `210 mJ/tok` dynamic, `28.8 tok/s` at `35.6 W`), FP16 `K=5` captures **64.4%** of maximum theoretically reachable wall savings. Confirmed on A16 (`−6%` HumanEval, `−4.5%` CNN/DM).
4. **Latency-Optimal Traps & Acceptance-Only DYGA Overshoot:**
   Picking the fastest draft length (`K=3`) wastes **+36.6% dynamic energy (`+320 ± 14 mJ/tok`)** on T4 FP16 GSM8K and **+31.8% (`+351 ± 24 mJ/tok`)** on T4 NF4 HumanEval; NF4 `K=3` burns `+10%` more dynamic energy than AR. Acceptance-only adaptive schedules (`dyga-{1,4,20}`, `+2/−1` update rule with equilibrium $p^K = 1/3 \implies K_{\text{eq}} \approx 10.4$) overshoot to `K̄ = 9.4–15.9`, burning **+16% to +37% more wall energy** and running slower than fixed `K=5`.
5. **Useful-vs.-Discarded Attribution (`dis_tail` Dominates Waste):**
   Discarded draft energy grows from `2.1%` (`K=1`) to `23.9%` (`560 mJ/tok` at `K=8`) on GSM8K and **`44.6%` (`2,387 mJ/tok`, `1.53×` AR)** on T4 CNN/DM, with rejected draft tails (`dis_tail`) causing **82–84%** of all waste (`draft.attn` = `46%`, `norms` = `13%`).
6. **End-to-End Component Energy Shift:**
   Moving from AR to `K=5`, FP16 `target.mlp` drops **7.3×** (`2,313 → 316 mJ/tok`, `−27%` below NF4's `431 mJ/tok`), while **`draft.attn` becomes the #1 energy consumer overall (`587 / 564 mJ/tok = 26–30%`)**.

---

## Repository Structure

```text
PAA_PROJECT/
├── README.md                          # Project overview and headline findings (this file)
└── specdec/                           # Core codebase, tests, notebooks, and unified results
    ├── README.md                      # Detailed architecture, protocol, and CLI reference
    ├── BASELINE.md                    # Runbook for lossless K-sweeps and checkpointing
    ├── CLEAR.md                       # Runbook for Hardened CLEAR profiling and gating
    ├── requirements.txt               # Python dependencies
    ├── run_baseline.py                # COGA / DYGA sweeps with NVML metering & JSONL resume
    ├── run_clear.py                   # Hardened CLEAR capture, in-pass anchor, replay, amplify, gate
    ├── analyze.py                     # Curve aggregation, CLEAR composition, validation & waste CSVs
    ├── probe_env.py                   # GPU capability, NVML sensor period, and stability check
    ├── prefetch.py                    # Pre-download HuggingFace checkpoints and datasets
    ├── plan_run.py                    # VRAM & wall-clock estimator across GPU profiles
    ├── diagnose_replay.py             # Audit CLEAR replay kernels against real in-pass timings
    ├── diagnose_divergence.py         # Debug speculative-vs-greedy logit divergence
    ├── trace_spec.py                  # Token-level accept/reject trace generator (HTML + JSON)
    ├── patch_trace.py                 # Trace HTML utility
    ├── kaggle_run.sh / run_slot.sh    # Automated CLI runners for Kaggle and GPU slots
    ├── specdec/                       # Core library package
    │   ├── configs.py                 # Model pairs, COGA/DYGA schedules, DUTTA_PROTOCOL, GPU profiles
    │   ├── memory.py                  # Exact config.json VRAM accounting (incl. fp16 embeddings)
    │   ├── datasets.py                # GSM8K, HumanEval, CNN/DM loaders (seeded, chat-templated)
    │   ├── kv.py                      # HF DynamicCache rollback isolation
    │   ├── engine.py                  # Lossless draft -> verify -> accept/reject -> rollback loop
    │   ├── meters.py                  # Coarse NVML energy & phase timing meters
    │   ├── clear.py                   # Hardened CLEAR engine (capture, anchor, replay, amplify, gate, compose)
    │   └── checkpoint.py              # Predictive deadlines, SIGTERM handling, .meta.json fingerprinting
    ├── tests/
    │   ├── test_lossless.py           # Exact greedy & rejection-sampling correctness suite
    │   └── test_clear.py              # Replay fidelity, frozen-KV, call-count & gate test suite
    ├── notebooks/                     # Reproducible Kaggle T4 Session 1 & Session 2 notebooks
    │   ├── README.md
    │   ├── kaggle_session1_clear_and_paired.ipynb
    │   └── kaggle_session2_tasks_and_stretch.ipynb
    ├── reports/                       # Earlier progress report PDFs
    └── results/                       # Unified directory for ALL validated sweeps, CLEAR profiles & archives
        ├── README.md                  # Complete inventory of active & archived files
        ├── clear-t4-3b-nf4.json       # Validated T4 NF4 CLEAR library (375 keys)
        ├── clear-t4-3b-fp16-target.json # Validated T4 FP16 target CLEAR library (307 keys)
        ├── 3b-{nf4,fp16}.json         # T4 GSM8K n=256 K=1..8 sweeps
        ├── t4-paired-3b-*.json        # Same-session paired T4 GSM8K validation sweeps
        ├── t4-3b-nf4-*.json           # Session 2 T4 HumanEval, CNN/DM, K=9..16 & DYGA sweeps
        ├── humaneval-*.json, cnndm-*.json, 3b-*-k9to16.json, 7b-nf4.json  # A16 sweeps (kept separate)
        ├── mvp-*.{txt,csv}            # Validated analysis, curve, validation & waste tables
        ├── legacy-clear-results/      # Archived pre-hardening T4 & A16 gate-failed CLEAR runs
        ├── legacy-gpu-result/         # Early RTX Pro raw archives
        ├── archive-stale/             # Archived pre-fix CSVs & Nov 11 FP16 tarball (do not quote)
        └── clear-diagnosis/           # Replay & gate diagnostic logs
```

---

## Quick Start

All commands run from `specdec/`:

```bash
cd specdec
pip install -r requirements.txt

# 1. Run CPU correctness & CLEAR plumbing test suites (~1-2 min, no downloads)
python tests/test_lossless.py
python tests/test_clear.py

# 2. Validate existing T4 CLEAR libraries (no GPU required)
python run_clear.py --check results/clear-t4-3b-nf4.json --gate-max-w 75
python run_clear.py --check results/clear-t4-3b-fp16-target.json --gate-max-w 75

# 3. Reproduce validated T4 GSM8K NF4 & FP16 analysis, component split, and waste tables
python analyze.py results/3b-nf4.json --clear results/clear-t4-3b-nf4.json
python analyze.py results/3b-fp16.json \
    --clear results/clear-t4-3b-nf4.json results/clear-t4-3b-fp16-target.json

# 4. Reproduce zero-shot cross-task T4 validation (HumanEval & CNN/DM)
python analyze.py results/t4-3b-nf4-humaneval64.json --clear results/clear-t4-3b-nf4.json
python analyze.py results/t4-3b-nf4-cnndm64.json --clear results/clear-t4-3b-nf4.json
```

For step-by-step instructions to run new sweeps, CLEAR captures, or Kaggle sessions:
- Codebase & protocol details → [`specdec/README.md`](specdec/README.md)
- Sweep execution & checkpointing → [`specdec/BASELINE.md`](specdec/BASELINE.md)
- Hardened CLEAR profiling & gating → [`specdec/CLEAR.md`](specdec/CLEAR.md)
- Kaggle Session 1 & 2 notebooks → [`specdec/notebooks/README.md`](specdec/notebooks/README.md)
- Full results catalog → [`specdec/results/README.md`](specdec/results/README.md)

---

## Hardware Discipline, Limitations & Future Scope

- **Strict Per-Device Separation:** Tesla T4 (70 W TDP, CC 7.5) and NVIDIA A16 (62.5 W TDP, CC 8.6) results are never combined on one axis or table; `analyze.py` enforces this automatically unless `--allow-mixed` is explicitly passed.
- **Observed Limitations:**
  - Steady-state CLEAR predicts **wall-energy $K^*$ (`6/6`)**, but does not model transient `~100–130 ms` DVFS power decay on power-capped GPUs (causing `|ΔK|=2–3` on dynamic-energy $K^*$).
  - Hardened CLEAR was validated on `Qwen2.5-3B ← 0.5B` (batch size 1, greedy) on Tesla T4; A16 fine-layer CLEAR runs failed the anchor gate (`0.5–0.7×` kernel mismatch) and are explicitly archived rather than quoted.
  - `5–8` borderline cold-cache `L0` anchor keys sit at `0.69–0.70×` against the `0.70×` threshold.
- **Future Scope:** Energy-aware dynamic scheduling (replacing acceptance-only DYGA with a CLEAR/DVFS-aware controller), transient DVFS-aware CLEAR modeling, larger target scaling (`7B`/`14B`/`70B`) and multi-GPU / batch > 1 profiling, and `draft.attn` kernel optimization (e.g., FlashDecoding / GQA fusion).
