"""
verify.py — Final verification script.

Loads results/metrics.json and prints a clean 8-row comparison table,
then runs predict.py for both seq_len=4 and seq_len=10 models.

Usage:
  python src/verify.py
"""

import json
import os
import subprocess
import sys

PROJECT_DIR = os.path.join(os.path.dirname(__file__), "..")
METRICS_PATH = os.path.join(PROJECT_DIR, "results", "metrics.json")


def print_table(results: dict) -> None:
    COL = [24, 8, 12, 12, 12]
    header = f"{'Model':<{COL[0]}} {'seq_len':>{COL[1]}} {'Perplexity':>{COL[2]}} {'Top-5 Acc':>{COL[3]}} {'Train(min)':>{COL[4]}}"
    sep = "-" * sum(COL) + "----"

    print("\n" + "=" * 70)
    print("  FULL 8-MODEL COMPARISON  (loaded from results/metrics.json)")
    print("=" * 70)
    print(header)
    print(sep)

    for seq_key in ["seq4", "seq10"]:
        seq_len = int(seq_key.replace("seq", ""))
        for entry in results[seq_key]:
            name = entry["model"]
            perp = entry["perplexity"]
            acc = entry["top5_accuracy"] * 100
            mins = entry["training_time_sec"] / 60
            winner = "  <-- WINNER" if name == "rnn_large_seq10" else ""
            print(f"{name:<{COL[0]}} {seq_len:>{COL[1]}} {perp:>{COL[2]}.2f} "
                  f"{acc:>{COL[3]-1}.1f}% {mins:>{COL[4]}.1f}{winner}")
        print(sep)

    print()
    print("Metrics: Perplexity (lower=better)  |  Top-5 Accuracy (higher=better)")
    print("         RNN trained on NVIDIA L40S GPU  |  HMM trained on CPU (Baum-Welch)")
    print()


def run_predictions() -> None:
    python = sys.executable
    script = os.path.join(PROJECT_DIR, "src", "predict.py")
    seed = "the market is"

    for seq_len in [4, 10]:
        print("=" * 70)
        print(f"  PREDICTION DEMO  (seq_len={seq_len}, top_k=5, generate=5)")
        print("=" * 70)
        result = subprocess.run(
            [python, script,
             "--seed", seed,
             "--top_k", "5",
             "--generate", "5",
             "--seq_len", str(seq_len)],
            capture_output=False,
            cwd=PROJECT_DIR,
        )
        if result.returncode != 0:
            print(f"[verify] predict.py exited with code {result.returncode}")
        print()


def main() -> None:
    if not os.path.exists(METRICS_PATH):
        print(f"[verify] ERROR: {METRICS_PATH} not found. Run evaluate.py first.")
        sys.exit(1)

    with open(METRICS_PATH) as f:
        results = json.load(f)

    print_table(results)
    run_predictions()

    print("=" * 70)
    print("  VERIFICATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
