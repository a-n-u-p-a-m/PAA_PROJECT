# Hardened CLEAR Runbook (`run_clear.py`)

Component-level energy profiling for **both** models (`Qwen2.5-0.5B` draft and `Qwen2.5-3B` target in NF4 and FP16), followed by validated $E(K)$ composition and useful-vs.-discarded joule attribution.

Baseline sweeps (`run_baseline.py`) record per-round execution counts (`round_detail`); `run_clear.py` supplies the calibrated per-call energy and latency of each hardware component once per GPU & precision:

```text
run_clear.py   capture -> in-pass CUDA anchor -> bit-exact replay check -> amplify -> gate
                                                                          -> clear-t4-3b-*.json
analyze.py SWEEP --clear clear-t4-3b-*.json  -> E(K), component split, validation & waste tables
```

---

## What Gets Measured

Each model is decomposed into identical hardware-aligned components:

| component | operation | keyed by |
|---|---|---|
| `embed` | token embedding lookup | rows (`q`) |
| `rope` | rotary `cos`/`sin` position tables | rows (`q`) |
| `norm_in`, `norm_post` | pre-attention and pre-MLP RMSNorms | rows (`q`) |
| `attn` | QKV proj + RoPE + KV concat + SDPA + `o_proj` | rows (`q`), **context bin (`kv`)** |
| `mlp` | gate/up/down projections + SiLU | rows (`q`) |
| `norm` | final RMSNorm | rows (`q`) |
| `lm_head` | vocabulary projection (`logits_to_keep` rows only) | rows (`q`) |
| `layer` | full decoder block (for additivity check) | rows (`q`), **context bin (`kv`)** |
| `forward` | full model forward pass (builds total composed $E(K)$) | rows (`q`), **context bin (`kv`)** |
| `prefill` | initial prompt pass, charged per prompt token | — |

- **Rows (`q`):** `1` for standard draft steps (`2` immediately after a fully accepted round), `K + 1` for target verification, and `1` for autoregressive decoding.
- **Representative layers (`--layers rep`):** First (`L0`), middle, and last decoder layers are measured and scaled by layer count.
- **Frozen single-layer KV cache:** Replaying `attn` against a live HF cache would append on every repetition; `clear.py` uses a frozen cache wrapper that executes real concatenation without retaining appended entries.
- **Total vs. Split:** Total $E(K)$ is composed from `forward` keys (what the hardware actually executed), while the component split decomposes that total and reports any residual (`kernel launch`, residual adds, mask setup) as `unattributed`.

---

## Hardening Safeguards (Rev 3)

Standard CLEAR checks (replay accuracy, `<10%` RSD, and forward additivity) missed real cuBLAS kernel-selection mismatches and thermal/idle drift. Our hardened implementation adds:

1. **Pre-load cold `idle_watts`:** Measured before model loading and after cooling, preventing post-load thermal elevation from distorting dynamic energy (`E_dyn = E_wall − P_idle · t`).
2. **Non-nested leaf-only `InPassTimer` (Stage 1b Anchor):** Times every component *in place* during real decoding via asynchronous CUDA events (zero sync inside the loop) without nested-hook overhead. `clear.gate()` enforces amplified time ∈ `[0.7×, 1.4×]` of in-pass time (components `< 0.2 ms` warn rather than fail because launch-bound gaps inflate stream spans).
3. **1.5 s thermal settle + tick-aligned amplification:** Each key runs untimed for `--settle-ms 1500` so the GPU power state belongs to that component, then executes 5 back-to-back trials aligned strictly to NVML's ~101 ms counter ticks (`≥ 20` ticks / ~2 s per trial) with a chunk floor (`≥ 8` calls) to prevent counter aliasing.
4. **Automated quality gate (`--gate --gate-max-w 75`):** Exits with code `3` on any replay mismatch, `>10%` keys above `10%` RSD, `>5%` metering overhead, forward additivity outside `[0.8, 1.25]`, **part slower than whole**, **anchor ratio outside `[0.7, 1.4]`**, power above `--gate-max-w`, or cross-process spread `>25%` under `--repeat`.
5. **Cross-process repeatability (`--repeat N`):** Re-executes in fresh Python processes to catch per-process cuBLAS workspace/kernel pick drift (pinned with `CUBLAS_WORKSPACE_CONFIG`).

---

## Step 0 — CPU Unit Tests (~20 s)

```bash
python tests/test_clear.py
```

Verifies input capture shapes, bit-exact replay fidelity, frozen-KV non-growth, exact call-count reconstruction from `round_detail`, and `clear.gate()` failure modes.

---

## Step 1 — Pre-Flight Check & VM Health Gate (Kaggle T4)

Always pin a single GPU (`CUDA_VISIBLE_DEVICES=0`) on Kaggle `T4 x2` and verify host CPU health before committing to a full CLEAR pass:

```bash
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/kaggle/working/hf
python tests/test_lossless.py && python tests/test_clear.py
python probe_env.py --json results/env.json
python run_clear.py --profile kaggle-t4 --quick --repeat 2 --gate --gate-max-w 75 \
    --out results/clear-3b-nf4-quick.json
```

Check that:
- `idle_watts` is `24–31 W` and `draft/forward/q1/kv0` is `≤ 42 ms` (if higher, restart the Kaggle VM to escape a throttled host CPU).
- `N/N replays reproduce their output exactly`.
- Every amplified key is free of `!!` and cross-process spread stays well below `25%` (our validated Session 1 pre-flight achieved `0.1–9.2%` spread).

To gate any existing CLEAR JSON offline (no GPU needed):

```bash
python run_clear.py --check results/clear-t4-3b-nf4.json --gate-max-w 75
python run_clear.py --check results/clear-t4-3b-fp16-target.json --gate-max-w 75
```

---

## Step 2 — Full T4 CLEAR Runs (NF4 + FP16 Target)

```bash
# 1. Full NF4 pass (FP16 draft + NF4 target, 375 keys, ~1.8 h on T4)
python run_clear.py --profile kaggle-t4 --quant nf4 \
    --deadline 600m --resume --gate --gate-max-w 75 \
    --out results/clear-t4-3b-nf4.json

# 2. FP16 target-only pass (borrows the identical FP16 draft from NF4, 307 keys, ~1.3 h on T4)
python run_clear.py --profile kaggle-t4 --quant float16 --roles target \
    --deadline 600m --resume --gate --gate-max-w 75 \
    --out results/clear-t4-3b-fp16-target.json
```

**How multi-file CLEAR merging works:** When both files are passed to `analyze.py --clear`, the FP16 file replaces the NF4 `target` wholesale (never mixing keys across precisions), while the `fp16` `draft` is reused verbatim from `clear-t4-3b-nf4.json`.

---

## Step 3 — Composition, Validation & Waste Attribution

```bash
# NF4 GSM8K (256 prompts) — wall energy (default), dynamic energy, or time
python analyze.py results/3b-nf4.json \
    --clear results/clear-t4-3b-nf4.json \
    --clear-metric energy_mj \
    --csv results/mvp-nf4-256p-curve.csv \
    --validation-csv results/mvp-nf4-256p-validation.csv \
    --waste-csv results/mvp-nf4-256p-waste.csv

# FP16 GSM8K (256 prompts) — composes NF4 file's FP16 draft + FP16 target file
python analyze.py results/3b-fp16.json \
    --clear results/clear-t4-3b-nf4.json results/clear-t4-3b-fp16-target.json \
    --csv results/mvp-fp16-256p-curve.csv \
    --validation-csv results/mvp-fp16-256p-validation.csv \
    --waste-csv results/mvp-fp16-256p-waste.csv

# Zero-shot cross-task T4 validation (reusing GSM8K-calibrated CLEAR library without re-profiling)
python analyze.py results/t4-3b-nf4-humaneval64.json --clear results/clear-t4-3b-nf4.json
python analyze.py results/t4-3b-nf4-cnndm64.json --clear results/clear-t4-3b-nf4.json
```

Use `--clear-metric {energy_mj,dynamic_mj,time_ms}` to switch between wall energy, dynamic energy above idle, and composed latency.

### Validated T4 CLEAR Summary (`results/clear-t4-3b-*.json`)

- **Coverage & Fidelity:** `682` calibrated keys (`375` NF4 + `307` FP16 target), `2,790/2,790` bit-exact replays, `100% < 10%` RSD, `0` part>whole violations, `+3.0–3.5%` metering overhead, `265/270` (NF4) and `299/307` (FP16) anchor pass (the 5–8 remaining keys are borderline cold-cache `L0` layers at `0.69–0.70×` against the `0.70×` threshold).
- **Falsifiable $K^*$ Test (`6/6` Wall PASS):** Predicts exact NVML wall-energy $K^*$ (`|ΔK|=0`) on GSM8K NF4 256p (`5=5`), GSM8K FP16 256p (`5=5`), paired FP16 (`5=5`), zero-shot HumanEval (`5=5`), and zero-shot CNN/DM (`1=1`), and `|ΔK|=1` (`6 vs 5`, `<0.3%` flat basin) on paired NF4.
- **Dynamic $K^*$ Transparency:** Steady-state CLEAR misses dynamic-energy $K^*$ by `|ΔK|=2–3` because live T4 speculative runs exhibit `~100–130 ms` transient DVFS power decay (`70.4 → 62.1 W` at `K=1..3` vs `51.3 → 46.2 W` at `K ≥ 4`).
- **A16 Gate Transparency:** Fine-layer CLEAR passes collected on NVIDIA A16 failed the anchor gate (`0.5–0.7×` kernel mismatch) and are archived in [`results/legacy-clear-results/a16-gate-failed/`](results/legacy-clear-results/a16-gate-failed/README.md) rather than composed.

---

## Auditing & Diagnosing Replay Kernels

To screen an older or suspect CLEAR JSON against live in-pass timings:

```bash
python diagnose_replay.py --profile kaggle-t4 --quant nf4 \
    --audit results/clear-t4-3b-nf4.json

# Isolate a single component's kernel behavior
python diagnose_replay.py --profile kaggle-t4 --quant float16 --components mlp lm_head
```

Mismatched cells must be **re-measured, never rescaled**: the GPU genuinely consumed that energy, but while executing a different kernel than the real forward pass.

---

## Troubleshooting

| symptom | cause & fix |
|---|---|
| Replay mismatch (large diff) | Missing captured input/state; stop and debug before measuring |
| `read 0 mJ` / window warnings | Sensor tick period not probed; rerun `probe_env.py` |
| `rsd >= 10%` on many keys | Competing GPU/CPU workload (e.g., two jobs on Kaggle `T4 x2`) or thermal throttling; pin `CUDA_VISIBLE_DEVICES=0` |
| First key after heavy op reads high | Residual power state; increase `--settle-ms` (default `1500`) |
| `gate: part slower than whole` or anchor outside `[0.7, 1.4]` | Isolated replay chose a different cuBLAS kernel than the full forward pass; inspect with `diagnose_replay.py` and do not compose |
| `gate: not reproducible in a fresh process` | Per-process cuBLAS workspace pick varies; check `CUBLAS_WORKSPACE_CONFIG` or report cross-process spread |
| `the sweep left NF4's unquantized modules in ...` | Sweep and CLEAR used different `--nf4-unquantized-dtype` (`compute` fp16 vs `checkpoint` bf16). All active sweeps in `results/` use the fixed `compute` (`float16`) default; pre-fix runs live in `results/archive-stale/` |
| `nearest used` warning in `analyze.py` | Sweep hit a row count (`q = K+1`) outside `--k` captured in CLEAR (e.g., composing a `K=9..16` sweep with a `K=1..8` CLEAR file) |
