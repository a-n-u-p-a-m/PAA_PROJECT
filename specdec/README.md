# `specdec` — Speculative Decoding & Hardened CLEAR Energy Profiling

Complete implementation of a **100% lossless** draft–verify speculative decoding engine, coarse NVML metering, and **Hardened CLEAR** (Component-Level Energy Assessment via Repetitions) profiling under the fixed protocol of Dutta et al. (*Findings of EACL 2026*, [arXiv:2602.09113](https://arxiv.org/abs/2602.09113)).

```text
specdec/
├── specdec/
│   ├── configs.py           # Model pairs, COGA/DYGA schedules, DUTTA_PROTOCOL, GPU profiles
│   ├── memory.py            # Exact VRAM accounting from real config.json architectures
│   ├── datasets.py          # GSM8K / HumanEval / CNN-DM loaders (seeded, chat-templated)
│   ├── kv.py                # Cache length + rollback, isolating HuggingFace cache-API churn
│   ├── engine.py            # draft -> verify -> accept/reject -> rollback (greedy + sampling)
│   ├── meters.py            # Per-phase timing and coarse NVML energy metering
│   ├── clear.py             # Hardened CLEAR: capture, in-pass anchor, frozen-KV replay, amplify, gate, compose
│   └── checkpoint.py        # Predictive deadlines, SIGTERM handling, .meta.json fingerprinting
├── run_baseline.py          # COGA / DYGA sweep runner with JSONL resume & NVML energy
├── run_clear.py             # Component-level CLEAR profiler + automated quality gate
├── analyze.py               # Energy-vs-K curve, CLEAR composition, validation & waste attribution
├── probe_env.py             # GPU arch check, NVML sensor period, and <10% RSD stability check
├── prefetch.py              # Pre-download checkpoints & datasets before metered GPU slots
├── plan_run.py              # VRAM fit and wall-clock sweep planner across GPU devices
├── diagnose_replay.py       # Audit CLEAR replay kernels against real in-pass timings
├── diagnose_divergence.py   # Debug speculative-vs-greedy logit mismatch
├── trace_spec.py            # Token-level accept/reject trace generator (HTML + JSON)
├── patch_trace.py           # Trace HTML post-processor
├── kaggle_run.sh            # End-to-end Kaggle CLEAR + gate wrapper
├── run_slot.sh              # Fixed-duration GPU slot runner
├── tests/
│   ├── test_lossless.py     # Greedy exact-match & rejection-sampling TV-distance gate
│   └── test_clear.py        # Capture, bit-exact replay, frozen-KV, call-count & gate tests
├── notebooks/               # Reproducible Kaggle T4 Session 1 & Session 2 notebooks
└── results/                 # All validated T4 & A16 sweeps, CLEAR libraries, CSVs & archives
```

- **Running sweeps & checkpointing → [`BASELINE.md`](BASELINE.md)**
- **Running Hardened CLEAR & gating → [`CLEAR.md`](CLEAR.md)**
- **Reproducing Kaggle Session 1 & 2 → [`notebooks/README.md`](notebooks/README.md)**
- **Browsing all validated & archived results → [`results/README.md`](results/README.md)**

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Verify correctness & CLEAR plumbing on CPU (~1-2 min, no downloads)
python tests/test_lossless.py
python tests/test_clear.py

# 2. Check model pairs, VRAM fit, and local GPU metering readiness
python run_baseline.py --list
python probe_env.py --json results/env.json

# 3. Offline synthetic smoke test (CPU)
python run_baseline.py --synthetic --device cpu --offline --limit 3 --out results/smoke.json
python analyze.py results/smoke.json

# 4. Inspect validated Tesla T4 results & CLEAR compositions (no GPU needed)
python run_clear.py --check results/clear-t4-3b-nf4.json --gate-max-w 75
python run_clear.py --check results/clear-t4-3b-fp16-target.json --gate-max-w 75

python analyze.py results/3b-nf4.json \
    --clear results/clear-t4-3b-nf4.json \
    --csv results/mvp-nf4-256p-curve.csv \
    --validation-csv results/mvp-nf4-256p-validation.csv \
    --waste-csv results/mvp-nf4-256p-waste.csv

python analyze.py results/3b-fp16.json \
    --clear results/clear-t4-3b-nf4.json results/clear-t4-3b-fp16-target.json \
    --csv results/mvp-fp16-256p-curve.csv \
    --validation-csv results/mvp-fp16-256p-validation.csv \
    --waste-csv results/mvp-fp16-256p-waste.csv
```

---

## Model Pairs & Exact VRAM Accounting

Primary experimental pair: **`qwen2.5-3b`** (`Qwen2.5-3B-Instruct ← Qwen2.5-0.5B-Instruct`), supplemented by **`qwen2.5-7b`** (`Qwen2.5-7B-Instruct ← Qwen2.5-0.5B-Instruct`) for target-size scaling on A16.

| config | target ← draft | NF4 | fp16 | on a 14.7 GB T4 |
|---|---|---:|---:|---|
| `qwen2.5-3b` | Qwen2.5-3B-Instruct ← Qwen2.5-0.5B-Instruct | 4.1 G | 8.6 G | **fp16 or NF4** |
| `qwen2.5-7b` | Qwen2.5-7B-Instruct ← Qwen2.5-0.5B-Instruct | 7.1 G | 18.2 G | NF4 only |
| `qwen3-4b` | Qwen3-4B ← Qwen3-0.6B | 5.0 G | 10.8 G | fp16 or NF4 |
| `qwen3-8b` | Qwen3-8B ← Qwen3-0.6B | 7.8 G | 19.6 G | NF4 only |

VRAM figures for Qwen pairs are computed exactly from each model's `config.json` by `specdec/memory.py` (`python -m specdec.memory 15`). A naive bytes-per-parameter estimate undercounts NF4 because `bitsandbytes` quantizes `nn.Linear` only — Qwen's 151,936-row embedding table remains in `float16` (28% of all parameters in `0.5B`).

**`Qwen2.5-3B ← Qwen2.5-0.5B`, 256-token prompt, `K=8`:**

| component | fp16 | NF4 target |
|---|---:|---:|
| target weights | 5.75 G | 1.91 G |
| draft weights (`fp16` in both) | 0.92 G | 0.92 G |
| KV caches (both models) | 0.02 G | 0.02 G |
| logits (`logits_to_keep`) | 0.01 G | 0.01 G |
| activations | 0.12 G | 0.12 G |
| CUDA context + workspace | 0.75 G | 0.75 G |
| **total** | **7.57 G** | **3.73 G** |

The engine passes `logits_to_keep` (`K+1` rows for target verify, `1` for draft) to avoid materialising `[1, P, 151936]` fp32 prefill logits (~560 MB on a 1,000-token CNN/DM prompt). Draft and target must share a tokenizer (`run_baseline.py` enforces vocabulary equality at startup): Qwen2.5 (`0.5B` draft → `3B`/`7B` target) and Qwen3 (`0.6B` draft → `4B`/`8B` target) form separate tokenizer ladders.

---

## Fixed Experimental Protocol (Dutta et al., EACL 2026)

> Dutta, Koley, Poddar, Misra, Podder, Balani, Ghosh, Ganguly.  
> *Benchmarking the Energy Savings with Speculative Decoding Strategies.*  
> Findings of the ACL: EACL 2026, 4737–4748. [arXiv:2602.09113](https://arxiv.org/abs/2602.09113)

`DUTTA_PROTOCOL` in `specdec/configs.py` is the single source of truth recorded in every output JSON alongside any `protocol_deviations`:

| knob | value | source |
|---|---|---|
| target quantization | NF4 (double quant) + matched FP16 comparison | paper §4 (QLoRA, Dettmers et al. 2023) |
| NF4 compute dtype | `float16` | consistent across CC 7.5 (T4) and CC 8.6 (A16) |
| NF4 unquantized modules (`lm_head`, norms) | `compute` (`float16`) | avoids 4.6× bf16 `lm_head` penalty on T4 (`--nf4-unquantized-dtype`) |
| draft precision | `float16`, unquantized | paper does not specify; held constant across target precisions |
| decoding | greedy (`do_sample=False`) | paper |
| batch size | `1`, sequential | paper |
| chat template | model-specific | paper |
| max new tokens | `256` | not stated in paper; recorded per run |
| dataset seed | `42` | not published; recorded per run |

**Datasets:** GSM8K (`n=256`, primary sweep), HumanEval (`n=164` on A16; `n=64` zero-shot on T4), CNN/DM (`n=256` on A16; `n=64` zero-shot on T4).  
**Strategies:** Default sweep is `COGA-1 … COGA-8` (plus `COGA-9 … COGA-16` brackets and autoregressive `AR`). `DYGA-{1,4,20}` (adaptive `+2/−1` draft length) is evaluated separately against the fixed-$K$ curve because its mean draft length $\bar{K}$ is an outcome rather than a controlled axis.

---

## Key Experimental Results (Verified Across 16 Sweeps, `20,712` Generations)

All validated outputs live in [`results/`](results/README.md). Tesla T4 (70 W TDP) and NVIDIA A16 (62.5 W TDP) are **strictly separated**.

### 1. Hardened CLEAR Validation & Falsifiable $K^*$ Test (`6/6` Wall Pass)

Validated on Tesla T4 (`clear-t4-3b-nf4.json`: 375 keys; `clear-t4-3b-fp16-target.json`: 307 keys; `2,790` bit-exact replays; `100% < 10%` RSD; `0` part>whole violations; `+3.0–3.5%` overhead):

| T4 Sweep | Dataset (`n`) | Precision | CLEAR Wall $K^*$ | NVML Wall $K^*$ | `|ΔK|` | Notes |
|---|---|---|---:|---:|---:|---|
| `3b-nf4.json` | GSM8K (`256`) | NF4 | `5` | `5` | `0` | Exact match |
| `3b-fp16.json` | GSM8K (`256`) | FP16 | `5` | `5` | `0` | Exact match |
| `t4-paired-3b-fp16-gsm8k.json` | GSM8K (`32`) | FP16 | `5` | `5` | `0` | Same-session paired |
| `t4-paired-3b-nf4-gsm8k.json` | GSM8K (`64`) | NF4 | `6` | `5` | `1` | Flat basin (`<0.3%` diff) |
| `t4-3b-nf4-humaneval64.json` | HumanEval (`64`) | NF4 | `5` | `5` | `0` | **Zero-shot** (no re-profile) |
| `t4-3b-nf4-cnndm64.json` | CNN/DM (`64`) | NF4 | `1` | `1` | `0` | **Zero-shot** (no re-profile) |

*Dynamic-energy $K^*$ caveat:* Steady-state CLEAR misses dynamic-energy $K^*$ by `|ΔK|=2–3` because real T4 speculative sweeps experience `~100–130 ms` transient DVFS decay (`70.4 → 62.1 W` at `K=1..3`, settling to `51.3 → 46.2 W` at `K ≥ 4`).

### 2. The Quantization Flip & `0.5B` Draft-Only Floor (Tesla T4, GSM8K `n=256`)

A common assumption is that 4-bit NF4 is always faster and more energy-efficient than FP16 at batch 1. Our measurements prove that this **flips under speculative decoding**:

| Regime (T4 GSM8K `n=256`) | NF4 Wall (mJ/tok) | FP16 Wall (mJ/tok) | NF4 Dyn (mJ/tok) | FP16 Dyn (mJ/tok) | Winner |
|---|---:|---:|---:|---:|---|
| Autoregressive (`q = 1`) | **3,242** | 3,890 | **1,383** | 1,923 | **NF4 (−17% wall)** |
| Speculative `K = 5` (`q = 6`) | 2,452 | **2,181** | 1,118 | **860** | **FP16 (−11% wall, −23% dyn)** |
| Same-session paired `K = 5` | 2,610 | **2,193** | 1,246 | **866** | **FP16 (−16% wall, −30% dyn)** |
| CLEAR-inferred `0.5B` Draft-Only Floor | — | *1,237* | — | *210* | Lower bound (`34.7 ms/tok`, `35.6 W`) |

**Kernel mechanism:** At `q = 1` (AR), `bitsandbytes` dispatches `gemv_4bit` (`40 W`, `2,820 mJ`). At `q = K+1 ≥ 2` (speculative verify), it switches to `dequant_4bit + cuBLAS GEMM` (`68 W`, `4,450 mJ`), whereas FP16 verify stays nearly flat (`67 W`, `3,150 mJ`, −29%). Confirmed on NVIDIA A16 (`−6%` wall on HumanEval, `−4.5%` on CNN/DM). Against the `0.5B` Draft-Only Floor, FP16 `K=5` captures **64.4%** of maximum theoretically reachable wall-energy savings.

### 3. Latency Traps, DYGA Overshoot & Waste Attribution

- **Latency-Optimal Trap:** Fastest `K=3` burns **+36.6% more dynamic energy (`+320 ± 14 mJ/tok`)** than `K=5` on T4 FP16 GSM8K and **+31.8% (`+351 ± 24 mJ/tok`)** on T4 NF4 HumanEval; NF4 `K=3` is `+10%` worse than AR.
- **DYGA Overshoot:** Acceptance-only `dyga-{1,4,20}` (`+2/−1` update rule, Markov equilibrium $p^K = 1/3 \implies K_{\text{eq}} \approx 10.4$) overshoot to `K̄ = 9.4 / 9.9 / 15.9` on T4 GSM8K (`t4-3b-nf4-gsm8k-dyga64.json`), burning `2,860–3,372 mJ/tok` (`+16%` to `+37%` more wall energy and slower than fixed `K=5`).
- **Waste & Component Shift:** Draft waste climbs from `2.1%` (`K=1`) to `23.9%` (`560 mJ/tok` at `K=8`) on GSM8K and **`44.6%` (`2,387 mJ/tok`, `1.53×` AR)** on T4 CNN/DM, with discarded draft tails (`dis_tail`) driving **82–84%** of waste (`draft.attn` = `46%`, `norms` = `13%`). From AR → `K=5`, FP16 `target.mlp` drops **7.3×** (`2,313 → 316 mJ/tok`) while **`draft.attn` becomes #1 overall (`587 / 564 mJ/tok = 26–30%`)**.

---

## Correctness Gate & Index Bookkeeping

Greedy speculative decoding must emit **token-identical** output to plain autoregressive decoding. `tests/test_lossless.py` verifies exact match across `COGA-{1,2,3,4,5,8}` and `DYGA-{1,4,20}` under four draft qualities (including 100%-accept identical draft and 0%-accept random draft) plus modified rejection sampling (TV distance `≤ 0.023` over 1,200 draws).

With prefix length `n` and drafts `d₁ … d_K`, the target runs **one** forward pass over `n + K` tokens using `logits_to_keep = K + 1`:
- row `n - 1 + i` judges draft `dᵢ`
- row `n + K - 1` supplies the bonus token when all `K` drafts are accepted

Every round emits between `1` and `K + 1` tokens. After accepting `m` drafts, both KV caches crop to `n + m` (`specdec/kv.py`). The draft cache holds at most `n + K - 1` positions prior to rollback because `d_K` is never fed back into the draft model before verification.

---

## Measurement Pitfalls Documented & Guarded in Code

1. **NVML Counter Aliasing (`101 ms` cadence on T4):** Measuring shorter than the sensor tick period reads `0 mJ` on most trials and an entire tick on a few (producing >200% fake RSD and `92.9 W` phase smearing). `probe_env.py` measures the exact tick period, and `clear.py` runs tick-aligned trials spanning `≥ 20` ticks (~2 s) after a 1.5 s settle.
2. **In-Pass Kernel Anchoring (`clear.py` stage 1b):** Bit-exact replay proves identical *outputs*, not identical *cuBLAS kernels*. Non-nested leaf-only CUDA-event hooks time each component inside the real forward pass; `clear.gate()` fails any amplified key outside `[0.7×, 1.4×]` (or `part > whole`, power `> --gate-max-w`, or `>10%` RSD).
3. **`bitsandbytes` Unquantized `bf16` `lm_head` Trap:** By default, `bitsandbytes` leaves `lm_head` in checkpoint dtype (`bf16` for Qwen2.5), which runs 4.6× slower on T4 for `q ≥ 2`. `run_baseline.py` and `run_clear.py` default to `--nf4-unquantized-dtype compute` (`float16`), and `analyze.py` warns on dtype mismatches.
4. **Strict Single-Device Composition:** `analyze.py` inspects `(device, model_pair, quant, dataset)` across input JSONs and refuses to merge incompatible files (e.g., T4 + A16) unless `--allow-mixed` is explicitly supplied.
5. **No Parallel Energy Jobs on Multi-GPU VMs:** On Kaggle `T4 x2`, always pin `CUDA_VISIBLE_DEVICES=0` — running two energy jobs concurrently shares host CPU dispatch and inflates RSD and draft latency.
6. **Hardware Compatibility:** P100 (CC 6.0, pre-Volta) has no NVML energy counter (`nvmlDeviceGetTotalEnergyConsumption`); Blackwell (`sm_120`) requires PyTorch ≥ 2.7 / CUDA 12.8 (`probe_env.py` checks `torch.cuda.get_arch_list()` up front).

---

## References

- Leviathan, Kalman & Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023.
- Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv 2023.
- Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. (NF4)
- Jain et al. *CLEAR: Component-Level Energy Assessment via Repetitions.* 2025.
- Dutta et al. *Benchmarking the Energy Savings with Speculative Decoding Strategies.* Findings of EACL 2026. [arXiv:2602.09113](https://arxiv.org/abs/2602.09113)
