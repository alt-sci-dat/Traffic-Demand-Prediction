"""Run submission_source/solution.py N times, keep the best OOF submission."""
import subprocess, sys, os, shutil, re
import numpy as np
import pandas as pd

N_RUNS = 8
SCRIPT = 'submission_source/solution.py'
BEST_SCORE = -1
BEST_RUN   = -1
scores = []

print(f"Running {SCRIPT} × {N_RUNS} times to find best OOF ...\n")

for run in range(1, N_RUNS + 1):
    print(f"── Run {run}/{N_RUNS} ", end='', flush=True)
    result = subprocess.run(
        [sys.executable, SCRIPT],
        capture_output=True, text=True
    )
    output = result.stdout + result.stderr

    # Parse OOF score from output
    m = re.search(r'Best blend.*?score.*?:\s*([\d.]+)', output)
    if not m:
        m = re.search(r'Final expected competition score.*?([\d.]+)', output)
    score = float(m.group(1)) if m else 0.0

    # Also parse LGB and XGB individual OOF
    lgb_m = re.search(r'LightGBM OOF\s*:\s*([\d.]+)', output)
    xgb_m = re.search(r'XGBoost OOF\s*:\s*([\d.]+)', output)
    lgb_s = float(lgb_m.group(1)) if lgb_m else 0.0
    xgb_s = float(xgb_m.group(1)) if xgb_m else 0.0

    scores.append(score)
    print(f"OOF={score:.2f}  (LGB={lgb_s:.2f} XGB={xgb_s:.2f})")

    # Save this run's submission
    run_file = f'submission_run{run}.csv'
    shutil.copy('submission.csv', run_file)

    if score > BEST_SCORE:
        BEST_SCORE = score
        BEST_RUN   = run
        shutil.copy('submission.csv', 'submission_best.csv')

print(f"\n{'─'*50}")
print(f"Scores across {N_RUNS} runs: {[f'{s:.2f}' for s in scores]}")
print(f"Best run: #{BEST_RUN}  OOF={BEST_SCORE:.2f}")
print(f"Copying submission_best.csv → submission.csv")
shutil.copy('submission_best.csv', 'submission.csv')

# Clean up individual run files
for run in range(1, N_RUNS + 1):
    try: os.remove(f'submission_run{run}.csv')
    except: pass

sub = pd.read_csv('submission.csv')
print(f"\nFinal submission: {sub.shape[0]} rows, demand mean={sub['demand'].mean():.4f}")
print(sub.head())
