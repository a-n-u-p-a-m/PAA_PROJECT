# Kaggle Execution Guide (Team 09 — MVP Runs for Dec 4)

Two ready-to-upload notebooks live in this folder:

1. [`kaggle_session1_clear_and_paired.ipynb`](kaggle_session1_clear_and_paired.ipynb) (~4.5–5.0 h on 1× T4)
   - **Run 0 (~12 min):** Unit tests + `probe_env.py` + `run_clear.py --quick --repeat 2 --gate` + **automatic VM health check** (`idle_watts` 24–31 W, `draft/forward/q1/kv0` ≤ 42 ms).
   - **Run 1A (~1.8 h):** Full T4 **NF4** CLEAR (`draft + target`, `K=1..8 + AR`, `--gate --gate-max-w 75`).
   - **Run 1B (~45 min):** Same-session paired **NF4** GSM8K sweep (`limit=64`, `--energy`) + Composed vs. Measured & Useful vs. Discarded tables.
   - **Run 2A (~1.3 h):** Full T4 **FP16** CLEAR (`--roles target`, borrowing Run 1A's FP16 draft, `--gate --gate-max-w 75`).
   - **Run 2B (~40 min):** Same-session paired **FP16** GSM8K sweep (`limit=32`, `--energy`) + Composed vs. Measured & Useful vs. Discarded tables.
   - Outputs `/kaggle/working/session1-mvp-clear.tar.gz`.

2. [`kaggle_session2_tasks_and_stretch.ipynb`](kaggle_session2_tasks_and_stretch.ipynb) (~1.5 h mandatory, ~2.6 h with stretch)
   - **Run 3A (~45 min):** T4 NF4 **HumanEval** sweep (`limit=64`, `K=1..8 + AR`, `--energy`) + Falsifiable $K^*$ test.
   - **Run 3B (~40 min):** T4 NF4 **CNN/DM** sweep (`limit=64`, `K=1..8 + AR`, `--energy`) + Falsifiable $K^*$ test.
   - **Run 4A (Optional, ~20 min):** T4 NF4 **DYGA-{1,4,20}** ablation (`limit=64`).
   - **Run 4B (Optional, ~45 min):** T4 NF4 **K=9..16** scout (`limit=64`).
   - Outputs `/kaggle/working/session2-mvp-tasks.tar.gz`.

## Step-by-Step on Kaggle

1. **Push updated `PAA_PROJECT` to GitHub** (recommended) — *or* zip `PAA_PROJECT/specdec/` and upload it as a private Kaggle Dataset.
2. Create a new Kaggle Notebook → **File → Import Notebook** → upload `kaggle_session1_clear_and_paired.ipynb`.
3. In the right-hand **Notebook options** sidebar:
   - **Accelerator:** `GPU T4 x2` (Cell 1 pins `CUDA_VISIBLE_DEVICES=0` so only one T4 runs; never run 2 energy jobs in parallel on T4×2).
   - **Internet:** **ON** (requires phone-verified Kaggle account).
   - *(If using a Kaggle Dataset instead of GitHub)* Click **Add Input** and attach your uploaded `specdec` dataset.
4. **Run Cells 1 & 2 interactively first** (do NOT click "Save & Run All" until Cell 2 prints `GO!`):
   - If Cell 2 raises `STOP: draft/forward/q1/kv0 > 42 ms`, click **Session Options → Factory Reset** (or stop/restart the session) once to land on an unthrottled host CPU, then re-run Cells 1 & 2.
5. Once Cell 2 prints **`GO!`**: run Cells 3 → 7 in order (or **Save Version → Save & Run All (Commit)** in the background — Kaggle keeps committing even if you close your browser!).
6. Download `/kaggle/working/session1-mvp-clear.tar.gz` from the notebook's **Output** tab and extract `results/clear-t4-3b-nf4.json` + `results/clear-t4-3b-fp16-target.json` into `PAA_PROJECT/specdec/results/`.
7. Repeat for `kaggle_session2_tasks_and_stretch.ipynb`:
   - Attach Session 1's notebook output (via **Add Input → Your Work → Notebooks**) so Session 2 automatically finds `clear-t4-3b-nf4.json` and prints the Falsifiable $K^*$ test tables live.
   - Download `/kaggle/working/session2-mvp-tasks.tar.gz`.
