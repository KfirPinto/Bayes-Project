"""
predict.py — CLI for next-word prediction using all trained models.

Usage:
  python src/predict.py --seed "The price of bitcoin is" --top_k 5
"""

import os
import sys
import argparse

import numpy as np

# Allow imports from the same src/ directory
sys.path.insert(0, os.path.dirname(__file__))

from data_prep import load_artifacts, get_index_to_word
import hmm_model as hmm_mod
import rnn_model as rnn_mod

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR = os.path.dirname(__file__)
PROJECT_DIR = os.path.join(SRC_DIR, "..")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")


def get_predictions(seed: str, top_k: int, vocab: dict, index_to_word: dict) -> dict:
    """
    Get top-K predictions from all 4 models for a given seed string.
    Returns a dict: model_name → list of predicted words (or error message).
    """
    predictions = {}

    # --- HMM models ---
    for name in ["hmm_small", "hmm_large"]:
        try:
            model, meta = hmm_mod.load_model(name)
            encoded = hmm_mod.encode_seed(seed, vocab)
            top_k_indices = hmm_mod.hmm_predict_top_k(model, encoded, k=top_k)
            predictions[name] = [index_to_word.get(i, f"<{i}>") for i in top_k_indices]
        except ValueError as e:
            predictions[name] = [f"WARNING: {e}"]
        except FileNotFoundError:
            predictions[name] = ["ERROR: model not found (run hmm_model.py first)"]
        except Exception as e:
            predictions[name] = [f"ERROR: {e}"]

    # --- RNN models ---
    for name in ["rnn_small", "rnn_large"]:
        try:
            model, meta = rnn_mod.load_model(name)
            encoded = rnn_mod.encode_seed(seed, vocab)
            top_k_indices = rnn_mod.rnn_predict_top_k(model, encoded, k=top_k)
            predictions[name] = [index_to_word.get(i, f"<{i}>") for i in top_k_indices]
        except ValueError as e:
            predictions[name] = [f"WARNING: {e}"]
        except FileNotFoundError:
            predictions[name] = ["ERROR: model not found (run rnn_model.py first)"]
        except Exception as e:
            predictions[name] = [f"ERROR: {e}"]

    return predictions


def print_predictions_table(seed: str, top_k: int, predictions: dict):
    """Print a side-by-side formatted table of predictions from all models."""
    model_names = list(predictions.keys())
    col_width = 18

    print("\n" + "=" * (col_width * len(model_names) + 4))
    print(f"NEXT-WORD PREDICTIONS  |  Seed: \"{seed}\"  |  Top-{top_k}")
    print("=" * (col_width * len(model_names) + 4))

    # Header row
    header = ""
    for name in model_names:
        header += f"{name:<{col_width}}"
    print(header)
    print("-" * (col_width * len(model_names)))

    # Prediction rows
    max_preds = max(len(v) for v in predictions.values())
    for i in range(max_preds):
        row = ""
        for name in model_names:
            preds = predictions[name]
            word = preds[i] if i < len(preds) else ""
            rank = f"{i+1}." if not word.startswith(("WARNING", "ERROR")) else ""
            cell = f"{rank} {word}" if rank else word
            row += f"{cell:<{col_width}}"
        print(row)

    print("=" * (col_width * len(model_names) + 4))
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Predict next words using all trained models."
    )
    parser.add_argument(
        "--seed",
        type=str,
        default="the price of bitcoin is",
        help="Seed text to use for prediction."
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of top predictions to show (default: 5)."
    )
    args = parser.parse_args()

    print(f"[predict] Loading vocab ...")
    vocab, _, _ = load_artifacts()
    index_to_word = get_index_to_word(vocab)

    print(f"[predict] Generating top-{args.top_k} predictions for: \"{args.seed}\"")

    predictions = get_predictions(args.seed, args.top_k, vocab, index_to_word)
    print_predictions_table(args.seed, args.top_k, predictions)


if __name__ == "__main__":
    main()
