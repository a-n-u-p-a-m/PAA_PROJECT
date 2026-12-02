# Kaggle T4 Execution Notebooks (Sessions 1 & 2)

Both Kaggle notebooks below have been **executed, verified (100% lossless exact greedy match), and archived** into [`../results/`](../results/README.md). Keep them here for full reproducibility of our validated Tesla T4 datasets and Hardened CLEAR libraries.

---

## Notebooks & Committed Outputs

1. **[`kaggle_session1_clear_and_paired.ipynb`](kaggle_session1_clear_and_paired.ipynb)** (~4.5–5.0 h on `1× T4`) — **Completed**
   - **Run 0 (~12 min):** CPU unit tests (`test_lossless.py`, `test_clear.py`) + `probe_env.py` + `run_clear.py --quick --repeat 2 --gate` (`0.1–9.2%` spread) + automated VM health check (`idle_watts` 24–31 W, `draft/forward/q1/kv0` ≤ 42 ms).
   - **Run 1A (~1.8 h):** Full T4 **NF4** Hardened CLEAR (`draft + target`, `K=1..8 + AR`, `--gate --gate-max-w 75`) → committed as [`../results/clear-t4-3b-nf4.json`](../results/clear-t4-3b-nf4.json) (`375` keys, `1,395/1,395` bit-exact replays).
   - **Run 1B (~45 min):** Same-session paired **NF4** GSM8K sweep (`n=64`, `--energy`) → [`../results/t4-paired-3b-nf4-gsm8k.json`](../results/t4-paired-3b-nf4-gsm8k.json) + `mvp-nf4-paired-*.{txt,csv}`.
   - **Run 2A (~1.3 h):** Full T4 **FP16** Hardened CLEAR (`--roles target`, borrowing Run 1A's FP16 draft, `--gate --gate-max-w 75`) → committed as [`../results/clear-t4-3b-fp16-target.json`](../results/clear-t4-3b-fp16-target.json) (`307` keys, `1,395/1,395` bit-exact replays).
   - **Run 2B (~40 min):** Same-session paired **FP16** GSM8K sweep (`n=32`, `--energy`) → [`../results/t4-paired-3b-fp16-gsm8k.json`](../results/t4-paired-3b-fp16-gsm8k.json) + `mvp-fp16-paired-*.{txt,csv}`.

2. **[`kaggle_session2_tasks_and_stretch.ipynb`](kaggle_session2_tasks_and_stretch.ipynb)** (~2.6 h on `1× T4`) — **Completed (`1,920/1,920` lossless rows)**
   - **Run 3A (~45 min):** T4 NF4 **HumanEval** sweep (`n=64`, `K=1..8 + AR`, `--energy`) → [`../results/t4-3b-nf4-humaneval64.json`](../results/t4-3b-nf4-humaneval64.json) + `mvp-t4-humaneval64-*.{txt,csv}` (**zero-shot CLEAR Wall $K^* = 5 = 5$, `|ΔK|=0`**).
   - **Run 3B (~40 min):** T4 NF4 **CNN/DM** sweep (`n=64`, `K=1..8 + AR`, `--energy`) → [`../results/t4-3b-nf4-cnndm64.json`](../results/t4-3b-nf4-cnndm64.json) + `mvp-t4-cnndm64-*.{txt,csv}` (**zero-shot CLEAR Wall $K^* = 1 = 1$, `|ΔK|=0`**).
   - **Run 4A (~20 min):** T4 NF4 **DYGA-{1,4,20}** ablation (`n=64`) → [`../results/t4-3b-nf4-gsm8k-dyga64.json`](../results/t4-3b-nf4-gsm8k-dyga64.json) + `mvp-t4-dyga64-*.{txt,csv}` (confirms `+2/−1` overshoot to `K̄ = 9.4–15.9`).
   - **Run 4B (~45 min):** T4 NF4 **`K=9..16`** bracket (`n=64`) → [`../results/t4-3b-nf4-k9to16-scout64.json`](../results/t4-3b-nf4-k9to16-scout64.json) + `mvp-t4-nf4-k9to16-scout64-*.{txt,csv}` (completes full T4 NF4 `K=1..16` curve).

---

## How to Re-Run on Kaggle

1. Create a new Kaggle Notebook → **File → Import Notebook** → upload `kaggle_session1_clear_and_paired.ipynb`.
2. In the right-hand **Notebook options** sidebar:
   - **Accelerator:** `GPU T4 x2` (Cell 1 pins `CUDA_VISIBLE_DEVICES=0` so only one T4 runs; never run two energy jobs concurrently on `T4 x2`).
   - **Internet:** **ON** (requires a phone-verified Kaggle account).
3. **Run Cells 1 & 2 interactively first** (wait for `GO!` before committing):
   - If Cell 2 raises `STOP: draft/forward/q1/kv0 > 42 ms`, click **Session Options → Factory Reset** once to land on an unthrottled host CPU, then re-run Cells 1 & 2.
4. Once Cell 2 prints **`GO!`**, run Cells 3 → 7 in order (or **Save Version → Save & Run All (Commit)** in the background).
5. To re-run Session 2, import `kaggle_session2_tasks_and_stretch.ipynb` and attach Session 1's output (or clone this repo directly, since `specdec/results/clear-t4-3b-nf4.json` is already committed).
