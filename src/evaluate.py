"""
evaluate.py — Evaluate and compare all trained models.

Computes for each of the 8 models across seq_len in [4, 10]:
  (hmm_small, hmm_large, rnn_small, rnn_large) x (seq4, seq10)
  - Perplexity (lower is better)
  - Top-5 Accuracy (higher is better)
  - Training Time (seconds)

Prints two formatted comparison tables (one per seq_len) and saves
results to results/metrics.json.
"""

import os
import sys
import json
import pickle

import numpy as np

# Allow imports from the same src/ directory
sys.path.insert(0, os.path.dirname(__file__))

from data_prep import load_artifacts
import hmm_model as hmm_mod
import rnn_model as rnn_mod

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR = os.path.dirname(__file__)
PROJECT_DIR = os.path.join(SRC_DIR, "..")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

TOP_K = 5
MAX_EVAL_SAMPLES = 500


def subsample_val(val_sequences: np.ndarray, n: int = MAX_EVAL_SAMPLES) -> np.ndarray:
    """Subsample val sequences to n rows for evaluation speed."""
    if len(val_sequences) <= n:
        return val_sequences
    rng = np.random.default_rng(42)
    idx = rng.choice(len(val_sequences), size=n, replace=False)
    return val_sequences[idx]


def evaluate_hmm(name: str, val_sequences: np.ndarray) -> dict:
    """Load and evaluate an HMM model."""
    print(f"[evaluate] Loading {name} ...")
    model, meta = hmm_mod.load_model(name)

    print(f"[evaluate] Computing perplexity for {name} ...")
    ppl = hmm_mod.hmm_perplexity(model, val_sequences)

    print(f"[evaluate] Computing top-{TOP_K} accuracy for {name} ...")
    acc = hmm_mod.hmm_top_k_accuracy(
        model, val_sequences, k=TOP_K, max_samples=MAX_EVAL_SAMPLES
    )

    result = {
        "model": name,
        "type": "HMM",
        "n_components": meta["n_components"],
        "perplexity": round(ppl, 4),
        "top5_accuracy": round(acc, 4),
        "training_time_sec": round(meta["training_time_sec"], 2),
    }
    print(f"[evaluate] {name}: perplexity={ppl:.2f}, top5_acc={acc:.4f}, "
          f"train_time={meta['training_time_sec']:.2f}s")
    return result


def evaluate_rnn(name: str, val_sequences: np.ndarray) -> dict:
    """Load and evaluate an RNN model (reads vocab_size/hidden_size from metadata)."""
    print(f"[evaluate] Loading {name} ...")
    meta_path = os.path.join(RESULTS_DIR, f"{name}_meta.pkl")
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    model, meta = rnn_mod.load_model(name, meta["vocab_size"], meta["hidden_size"])
    vocab_size = meta["vocab_size"]

    print(f"[evaluate] Computing perplexity for {name} ...")
    ppl = rnn_mod.rnn_perplexity(model, val_sequences, vocab_size)

    print(f"[evaluate] Computing top-{TOP_K} accuracy for {name} ...")
    acc = rnn_mod.rnn_top_k_accuracy(
        model, val_sequences, k=TOP_K, max_samples=MAX_EVAL_SAMPLES
    )

    result = {
        "model": name,
        "type": "RNN (Elman)",
        "hidden_size": meta["hidden_size"],
        "perplexity": round(ppl, 4),
        "top5_accuracy": round(acc, 4),
        "training_time_sec": round(meta["training_time_sec"], 2),
    }
    print(f"[evaluate] {name}: perplexity={ppl:.2f}, top5_acc={acc:.4f}, "
          f"train_time={meta['training_time_sec']:.2f}s")
    return result


def print_table(results: list, seq_len: int):
    """Print a formatted comparison table for a given seq_len."""
    print("\n" + "=" * 82)
    print(f"MODEL COMPARISON TABLE — seq_len={seq_len}")
    print("=" * 82)
    header = (f"{'Model':<22} {'Type':<16} {'Params':<16} "
              f"{'Perplexity':>12} {'Top-5 Acc':>10} {'Train(s)':>10}")
    print(header)
    print("-" * 82)

    for r in results:
        if r["type"] == "HMM":
            params = f"states={r['n_components']}"
        else:
            params = f"hidden={r['hidden_size']}"

        row = (
            f"{r['model']:<22} "
            f"{r['type']:<16} "
            f"{params:<16} "
            f"{r['perplexity']:>12.2f} "
            f"{r['top5_accuracy']:>10.4f} "
            f"{r['training_time_sec']:>10.2f}"
        )
        print(row)

    print("=" * 82)
    print("(Lower perplexity = better | Higher top-5 accuracy = better)")
    print()


def main():
    all_results = {}

    for seq_len in [4, 10]:
        print(f"\n[evaluate] ===== Evaluating models for seq_len={seq_len} =====")
        vocab, _, val_sequences = load_artifacts(seq_len)
        vocab_size = len(vocab)
        print(f"[evaluate] vocab_size={vocab_size}, val={val_sequences.shape}")

        # Subsample val to 500 rows for evaluation speed
        val_sub = subsample_val(val_sequences, MAX_EVAL_SAMPLES)
        print(f"[evaluate] Using {len(val_sub)} val samples for evaluation")

        results = []

        # Evaluate HMM models
        for cfg in ["hmm_small", "hmm_large"]:
            name = f"{cfg}_seq{seq_len}"
            try:
                result = evaluate_hmm(name, val_sub)
                results.append(result)
            except Exception as e:
                print(f"[evaluate] ERROR evaluating {name}: {e}")

        # Evaluate RNN models
        for cfg in ["rnn_small", "rnn_large"]:
            name = f"{cfg}_seq{seq_len}"
            try:
                result = evaluate_rnn(name, val_sub)
                results.append(result)
            except Exception as e:
                print(f"[evaluate] ERROR evaluating {name}: {e}")

        # Print comparison table
        if results:
            print_table(results, seq_len)

        all_results[f"seq{seq_len}"] = results

    # Save to JSON
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[evaluate] Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
