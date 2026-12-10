# Where Do the Joules Go in Speculative Decoding?

**Operator-Level GPU Energy Attribution, NF4 vs. FP16 Hardware Physics, and Multi-Task Validation**  
*Team 09 — Programming AI Accelerators (PAA), IIIT Hyderabad*  
Anupam Dwivedi (`2025201032`) · Ankit Kumar (`2025201022`) · Kanishk Kumar (`2025201035`)

[![Project Page](https://img.shields.io/badge/Project%20Page-Live%20Blog-3356D9?style=for-the-badge)](https://a-n-u-p-a-m.github.io/PAA_PROJECT/)
[![Final Report](https://img.shields.io/badge/Technical%20Report-PDF-1F3A8A?style=for-the-badge)](docs/assets/Team09_Final_Report.pdf)
[![Eval 1 Slides](https://img.shields.io/badge/Eval%201%20Slides-PDF-435066?style=for-the-badge)](docs/assets/Team09_Eval1_Slides.pdf)
[![Eval 2 Slides](https://img.shields.io/badge/Eval%202%20Slides-PDF-435066?style=for-the-badge)](docs/assets/Team09_Eval2_Slides.pdf)
[![Final Slides](https://img.shields.io/badge/Final%20Slides-PDF-237A3B?style=for-the-badge)](docs/assets/Team09_Final_Slides.pdf)

> **Read the full visual blog & project page:** **[`a-n-u-p-a-m.github.io/PAA_PROJECT`](https://a-n-u-p-a-m.github.io/PAA_PROJECT/)** (source in [`docs/index.html`](docs/index.html)).

---

## The Problem

Speculative decoding accelerates LLM inference by drafting $K$ tokens with a small draft model (`Qwen2.5-0.5B-Instruct`) and verifying all $K+1$ positions in a single parallel pass of the target model (`Qwen2.5-3B-Instruct` or `7B-Instruct`), preserving **100% lossless** greedy output. Prior benchmarks measure only coarse model-level energy (e.g., CodeCarbon at 1 s cadence), leaving open *which hardware kernels burn the joules*, *how much energy is lost to rejected draft tails*, and *why latency-optimal and energy-optimal draft lengths diverge*.

---

## Our Approach: Hardened CLEAR + Dual-GPU Rigorous Protocol

This repository implements a deterministic, lossless speculative decoding engine (`COGA-1..16` and adaptive `DYGA-{1,4,20}`), coarse NVML phase metering, and **Hardened CLEAR** (Component-Level Energy Assessment via Repetitions) under the fixed protocol of Dutta et al. (*Findings of EACL 2026*, [arXiv:2602.09113](https://arxiv.org/abs/2602.09113)):

- **Dual-Model Multi-Width `q`-Grid & `FrozenLayerCache`:** Profiles draft (`q ∈ {1,2}`, `68` keys) and target (`q = 1..9`, `307` keys per precision) across 3 representative layers and 3 KV-cache bins; replays real `torch.cat` KV updates without growing cache length.
- **Async Tick-Aligned Amplification:** Uses a `20 ms` background NVML poller slicing 5 continuous trials strictly at T4's `~101 ms` counter ticks (`~2 s/trial`) after a `1.5 s` thermal burn-in (`+3.0–3.5%` overhead, `100% < 10%` RSD).
- **Non-Nested CUDA-Event In-Pass Anchor & 8-Check Gate:** Times every module inside real decoding to catch stable-but-wrong cuBLAS kernel picks (`4.2–4.4×` bugs missed by vanilla CLEAR gates), plus `2,790/2,790` bit-exact replay verification and exact 5-way token-fate accounting (`prefill`, `verify`, `useful_draft`, `rejected_draft`, `discarded_tail`).

---

## Visual Highlights & Key Findings (`20,712` Lossless Generations, `16` Sweeps)

### 1. The Quantization Flip, `0.5B` Draft-Only Floor & `+36.6%` Latency Trap
On Tesla T4 (GSM8K `n=256`), 4-bit NF4 beats FP16 by **−17%** wall energy in autoregressive decoding (`3,242` vs `3,890 mJ/tok`), but under speculative decoding at `K=5`, **FP16 flips and wins by −11% wall (`2,181` vs `2,452 mJ/tok`; −16% same-session paired) and −23% dynamic (`860` vs `1,118 mJ/tok`)**. Root cause: at `q = K+1 ≥ 2`, `bitsandbytes` switches from `gemv_4bit` (`40 W`, `2,820 mJ`) to `dequant_4bit + cuBLAS GEMM` (`68 W`, `4,450 mJ`), whereas FP16 stays flat (`67 W`, `3,150 mJ`, −29%). Against a CLEAR-inferred **`0.5B` Draft-Only Floor** (`1,237 mJ` wall / `210 mJ` dyn), FP16 `K=5` captures **64.4%** of maximum reachable wall savings — while tuning for speed alone (`K=3`) wastes **+36.6% dynamic energy (`+320 ± 14 mJ/tok`)**.

![NF4 vs FP16 Quantization Flip, 0.5B Draft-Only Floor & K=3 Latency Trap](docs/assets/figures/fig4_nf4_vs_fp16_flip.png)

### 2. Hardware Measurement Physics: `101 ms` NVML Smearing & `~115 ms` T4 DVFS Decay
Coarse NVML reports an impossible **`92.9 W`** for FP16 `K=1` drafting on a 70 W T4 because verify (`67.0 W`) bleeds across the `101 ms` sensor tick into the `32 ms` draft window (CLEAR recovers true steady-state **`35.6 W`** draft / **`67.0 W`** verify). Simultaneously, live T4 power stays hot at `70.4 → 62.1 W` for `K=1..3` (draft `< 100 ms`) before relaxing to `51.3 → 46.2 W` at `K ≥ 4`, explaining why static CLEAR passes **`6/6` Wall $K^*$ (`5/6` exact)** while missing dynamic $K^*$ by `|ΔK|=2–3`.

![101 ms NVML Phase Smearing and T4 DVFS Decay](docs/assets/figures/fig2_power_smearing_dvfs.png)

### 3. Where the Joules Go: `dis_tail` (`82–84%` of Waste) & `draft.attn` (New `#1`)
Draft waste grows `10×` (`2.1% → 23.9%`, `560 mJ/tok` at `K=8`) on GSM8K and **`44.6%` (`2,387 mJ/tok`, `1.53×` AR)** on T4 CNN/DM, driven by post-mismatch discarded tails (`dis_tail`, `10.6×` explosion = `82–84%` of waste). End-to-end from AR to `K=5`, FP16 `target.mlp` drops **7.3×** (`2,313 → 316 mJ/tok`), while **`draft.attn` becomes the #1 energy consumer overall (`587 / 564 mJ/tok = 26–30%`)** and **`46%` of wasted draft joules** (`+13%` norms = `59%` fusion target).

![Useful vs Discarded Draft Joules](docs/assets/figures/fig5_useful_vs_discarded.png)

### 4. Zero-Shot Cross-Task Validation, Full `K=1..16` Bracket & DYGA Overshoot
Without re-profiling CLEAR, our GSM8K operator library predicts exact Wall $K^*$ (`|ΔK|=0`) on unseen T4 **HumanEval** (`5=5`, with the same `K=3` trap at `+31.8%` dynamic waste) and **CNN/DM** (`1=1`). Full `K=1..16` brackets confirm `K=5` is the global T4 minimum, while acceptance-only `dyga-{1,4,20}` (`+2/−1` Markov equilibrium $p^K = 1/3 \implies K_{\text{eq}} \approx 10.4$) overshoot to `K̄ = 9.4–15.9`, burning **+16% to +37% more wall energy** and running slower than fixed `K=5`. Strictly separated **NVIDIA A16** sweeps confirm the FP16 flip (`−6%` HumanEval, `−4.5%` CNN/DM) and show `Qwen2.5-7B` shifts `K* ≥ 8`.

![Zero-Shot Cross-Task T4 Validation, High-K Bracket & DYGA Overshoot](docs/assets/figures/fig7_t4_cross_task_dyga.png)

---

## Repository Structure

```text
PAA_PROJECT/
├── README.md                          # Project overview & visual highlights (this file)
├── docs/                              # GitHub Pages Project Page & Technical Blog
│   ├── index.html                     # Live interactive project page (GitHub Pages /docs)
│   ├── .nojekyll
│   └── assets/                        # 7 figures (300 DPI), Eval 1 traces, Final Report & Slides PDFs
└── specdec/                           # Core codebase, tests, notebooks, and unified results
    ├── README.md                      # Detailed architecture, protocol, and CLI reference
    ├── BASELINE.md                    # Runbook for lossless K-sweeps and checkpointing
    ├── CLEAR.md                       # Runbook for Hardened CLEAR profiling and gating
    ├── requirements.txt               # Python dependencies
    ├── run_baseline.py                # COGA / DYGA sweeps with NVML metering & JSONL resume
    ├── run_clear.py                   # Hardened CLEAR capture, in-pass anchor, replay, amplify, gate
    ├── analyze.py                     # Curve aggregation, CLEAR composition, validation & waste CSVs
    ├── probe_env.py / prefetch.py / plan_run.py / diagnose_replay.py / diagnose_divergence.py / trace_spec.py
    ├── specdec/                       # Core library package (configs, memory, datasets, kv, engine, meters, clear, checkpoint)
    ├── tests/                         # Exact greedy/sampling losslessness & CLEAR replay/gate test suites
    ├── notebooks/                     # Reproducible Kaggle T4 Session 1 & Session 2 notebooks
    └── results/                       # Unified directory for all 16 sweeps, CLEAR libraries, CSVs & archives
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

Detailed guides: [`specdec/README.md`](specdec/README.md) · [`specdec/BASELINE.md`](specdec/BASELINE.md) · [`specdec/CLEAR.md`](specdec/CLEAR.md) · [`specdec/notebooks/README.md`](specdec/notebooks/README.md) · [`specdec/results/README.md`](specdec/results/README.md)

---

## Hardware Discipline, Limitations & Future Scope

- **Strict Per-Device Separation:** Tesla T4 (70 W TDP, CC 7.5) and NVIDIA A16 (62.5 W TDP, CC 8.6) results are never combined on one axis or table; `analyze.py` enforces this automatically unless `--allow-mixed` is explicitly passed.
- **Observed Limitations:**
  - Steady-state CLEAR predicts **wall-energy $K^*$ (`6/6`)**, but does not model transient `~100–130 ms` DVFS power decay on power-capped GPUs (causing `|ΔK|=2–3` on dynamic-energy $K^*$).
  - Hardened CLEAR was validated on `Qwen2.5-3B ← 0.5B` (batch size 1, greedy) on Tesla T4; A16 fine-layer CLEAR runs failed the anchor gate (`0.5–0.7×` kernel mismatch) and are transparently archived rather than quoted.
  - `5–8` borderline cold-cache `L0` anchor keys sit at `0.69–0.70×` against the `0.70×` threshold.
- **Future Scope:** 2-state DVFS-aware CLEAR (`τ ≈ 115 ms`), CLEAR-guided energy-aware DYGA controllers, larger target scaling (`14B–70B`), Marlin/AWQ/FP8 kernel cliffs, continuous batching (`B > 1`), and `draft.attn` kernel optimization (FlashDecoding / GQA fusion).
