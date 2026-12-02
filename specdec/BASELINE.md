# Baseline & Sweep Runbook (`run_baseline.py`)

Step-by-step guide to running lossless speculative decoding sweeps (`COGA-1…8`, `COGA-9…16`, `DYGA-{1,4,20}`, and autoregressive `AR`) with optional NVML energy metering, predictive checkpointing, and curve analysis.

- **Acceptance rate** and **tokens per round** are properties of the model pair and prompts (device-independent).
- **Throughput (`tok/s`)** and **energy (`mJ/token`, wall & dynamic)** are strictly device-bound — never combine sweeps from different GPUs (e.g., Tesla T4 vs. NVIDIA A16) on the same axis.

---

## Step 0 — Dependencies & Pre-Fetching

`run_baseline.py` downloads ungated Qwen2.5 checkpoints via `transformers` and datasets via `datasets` on first use (no HuggingFace token needed):

| asset | size | handled by |
|---|---:|---|
| Python packages (`torch`, `transformers`, `bitsandbytes`, `datasets`, `pynvml`) | ~2–3 GB | `pip install -r requirements.txt` |
| `Qwen2.5-3B-Instruct` + `Qwen2.5-0.5B-Instruct` | ~6.7 GB | auto-downloaded (or `prefetch.py`) |
| `Qwen2.5-7B-Instruct` (for 7B scaling sweeps) | ~15 GB | auto-downloaded (or `prefetch.py`) |
| GSM8K / HumanEval / CNN-DM | 5 MB / <1 MB / ~1.3 GB | auto-downloaded |

Pre-download before metered GPU slots:

```bash
python prefetch.py --check            # inspect cache status
python prefetch.py                    # pull default qwen2.5-3b pair + gsm8k
```

Practical traps on hosted notebooks:
- **Kaggle disables Internet by default:** enable *Internet* in the right-hand Notebook options sidebar (requires phone verification).
- **Session-ephemeral caches:** point `HF_HOME` to persistent storage (`export HF_HOME=/kaggle/working/hf` on Kaggle) to avoid re-downloading 6.7 GB per session.
- **NF4 does not shrink downloads:** `bitsandbytes` quantizes *after* downloading `fp16`/`bf16` safetensors.

---

## Step 1 — Correctness Gate & Local Smoke Test

Always verify losslessness before running GPU sweeps:

```bash
pip install -r requirements.txt
python tests/test_lossless.py                      # CPU, no downloads, ~1 min
python run_baseline.py --profile local-4050 --selftest   # verifies exact match on real weights
```

Quick smoke test on a 6 GB laptop GPU (16 prompts × `{COGA-1,2,4,8}` × 128 tokens):

```bash
python run_baseline.py --profile local-4050 --out results/smoke-4050.json
python analyze.py results/smoke-4050.json
```

---

## Step 2 — Full Energy-Metered Sweeps (Tesla T4 / A16)

For validated energy measurements, run on an uncontested Volta+ GPU (e.g., Kaggle Tesla T4, CC 7.5, with `CUDA_VISIBLE_DEVICES=0` — never run two energy jobs concurrently on `T4 x2` because host CPU dispatch contention skews draft timing and energy).

```bash
# Check NVML energy counter, tick period, and <10% RSD stability first
python probe_env.py --json results/env.json

# Full 256-prompt GSM8K sweep (NF4 target, fp16 unquantized lm_head via default --nf4-unquantized-dtype compute)
python run_baseline.py --profile kaggle-t4 --quant nf4 --energy \
    --out results/3b-nf4.json --resume

# Matched FP16 target sweep (fits comfortably in 7.57 GB on 14.7 GB T4)
python run_baseline.py --profile kaggle-t4 --quant float16 --energy \
    --out results/3b-fp16.json --resume
```

**Why we sweep both NF4 and FP16:** Although NF4 beats FP16 in autoregressive decoding (`q=1`, `−17%` wall energy on T4), under speculative verification (`q = K+1 ≥ 2`) `bitsandbytes` switches from `gemv_4bit` (`40 W`) to `dequant_4bit + cuBLAS GEMM` (`68 W`), flipping the winner so **FP16 beats NF4 by −11% to −16% wall energy (`−23%` dynamic) at `K=5`**.

### Additional Sweep Modes

```bash
# Zero-shot cross-task sweeps (HumanEval / CNN-DM)
python run_baseline.py --profile kaggle-t4 --dataset humaneval --limit 64 --energy \
    --out results/t4-3b-nf4-humaneval64.json --resume
python run_baseline.py --profile kaggle-t4 --dataset cnndm --limit 64 --energy \
    --out results/t4-3b-nf4-cnndm64.json --resume

# High-K bracket (COGA-9..16)
python run_baseline.py --profile kaggle-t4 --limit 64 --energy \
    --strategy coga-9 coga-10 coga-11 coga-12 coga-13 coga-14 coga-15 coga-16 \
    --out results/t4-3b-nf4-k9to16-scout64.json --resume

# Adaptive DYGA ablation (evaluated separately from constant-K curves)
python run_baseline.py --profile kaggle-t4 --limit 64 --energy \
    --strategy dyga-1 dyga-4 dyga-20 \
    --out results/t4-3b-nf4-gsm8k-dyga64.json --resume
```

*(Note: Kaggle P100 is CC 6.0 and has **no** NVML energy counter — use `--profile kaggle-p100` only if you want fast latency/acceptance sweeps without `--energy`.)*

---

## Checkpointing Against Fixed Session Deadlines

Every completed row is appended immediately to `<out>.jsonl`, with settings fingerprinted in `<out>.meta.json`:

```bash
python run_baseline.py --profile kaggle-t4 --energy \
    --deadline 110m --reserve 3 --out results/run.json --resume
```

- **Predictive deadline:** Stops before starting a unit that would exceed `--deadline` minus `--reserve` (default `3 min`), writing a clean merged JSON and printing the resume command.
- **Signal handling:** First `SIGTERM` finishes the in-flight prompt cleanly and writes output; a second exits immediately.
- **Settings fingerprint (`.meta.json`):** Resuming with changed precision, prompt limit, or token budget is refused unless `--force-resume` is explicitly passed. Truncated trailing lines after a hard kill are dropped automatically.
- **Prompt-major ordering (default):** Runs all strategies on prompt 1, then prompt 2, etc., so any partial run still covers every $K$ value across a clean prompt subset (override with `--order strategy-major`).

---

## Step 3 — Analyzing Curves (`analyze.py`)

```bash
# Coarse NVML sweep table + CSV
python analyze.py results/3b-nf4.json --csv results/curve.csv

# Full CLEAR composition, composed-vs-measured validation, and useful-vs-discarded waste
python analyze.py results/3b-nf4.json \
    --clear results/clear-t4-3b-nf4.json \
    --csv results/mvp-nf4-256p-curve.csv \
    --validation-csv results/mvp-nf4-256p-validation.csv \
    --waste-csv results/mvp-nf4-256p-waste.csv
```

What to inspect in the output:
- **`accept`** should decline monotonically with $K$ (a non-monotonic jump indicates a rollback bug).
- **`tok/round`** must lie strictly within `[1, K+1]`.
- **`draft fwd/tok`** tracks draft forward passes per emitted token — the driver of the upward turn in $E(K)$.
- **Latency vs. Energy Optima:** Notice that throughput peaks earlier (`K=3` on T4 GSM8K) than wall/dynamic energy (`K=5`), creating a `+36.6%` dynamic-energy trap on FP16 GSM8K (`+31.8%` on NF4 HumanEval) if tuned purely for latency.
- **Device & precision guard:** `analyze.py` refuses to merge JSONs from different GPUs, precisions, or datasets unless `--allow-mixed` is passed.

Every sweep records per-round `round_detail` (`proposed`, `accepted`, `context_len`) for every prompt, giving `analyze.py --clear` the exact execution counts $N_{\text{component}}(K)$ needed to compose $E(K)$ without re-running CLEAR per $K$ or per task.

---

## Troubleshooting

| symptom | cause & fix |
|---|---|
| `--selftest` fails | Speculative loop does not match greedy AR; do not trust any numbers until fixed |
| Acceptance ~0% at all $K$ | Tokenizer mismatch or wrong draft dtype (`run_baseline.py` checks vocab equality) |
| Acceptance 100% at all $K$ | Draft and target point to the same checkpoint |
| NF4 sweep unexpectedly slow (~16 tok/s) | Old `--nf4-unquantized-dtype checkpoint` left `lm_head` in `bf16` (4.6× penalty on T4); keep the default `compute` (`float16`) |
| `refusing to merge incompatible sweeps` | Input JSONs span different GPUs, precisions, or datasets; analyze per device |
| `no kernel image is available` | PyTorch build predates GPU architecture (e.g., Blackwell `sm_120` needs torch ≥ 2.7 / cu128) |
| `nvmlDeviceGetTotalEnergyConsumption` unavailable | Pre-Volta GPU (e.g., P100 CC 6.0); omit `--energy` or switch to T4/A16 |
