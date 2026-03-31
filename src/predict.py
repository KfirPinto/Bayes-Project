"""
predict.py — CLI for next-word prediction and text generation using all trained models.

Usage:
  python src/predict.py --seed "the market is" --top_k 5 --generate 5 --seq_len 10
"""

import argparse
import os
import sys
import pickle

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from data_prep import load_artifacts, get_index_to_word
from hmm_model import load_model as hmm_load_model, hmm_predict_with_probs, encode_seed as hmm_encode_seed
from rnn_model import load_model as rnn_load_model, rnn_predict_with_probs, encode_seed as rnn_encode_seed

SRC_DIR = os.path.dirname(__file__)
PROJECT_DIR = os.path.join(SRC_DIR, "..")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

# Special token indices to always exclude from predictions and generated text.
# <PAD>=0 and <UNK>=1 are never meaningful next-word candidates.
SPECIAL_TOKEN_INDICES = {0, 1}


def filtered_predict(predict_fn, context, k):
    """
    Wrapper around any predict_with_probs function that strips special tokens
    (<PAD>=0, <UNK>=1) from results.

    Requests k + len(SPECIAL_TOKEN_INDICES) + 5 candidates to ensure we always
    have enough real vocabulary words after filtering.
    Returns (top_k_indices, top_k_probs) containing only real words.
    """
    fetch_k = k + len(SPECIAL_TOKEN_INDICES) + 5
    top_idxs, probs = predict_fn(context, fetch_k)
    filtered = [(idx, p) for idx, p in zip(top_idxs, probs)
                if idx not in SPECIAL_TOKEN_INDICES]
    filtered = filtered[:k]
    if not filtered:
        # Fallback: return whatever we have (should never happen with a real vocab)
        filtered = list(zip(top_idxs, probs))[:k]
    indices, probabilities = zip(*filtered)
    return list(indices), list(probabilities)


def format_predictions(words, probs):
    """Format: 'rising (45.2%), falling (18.7%)'"""
    return ", ".join(f"{w} ({p*100:.1f}%)" for w, p in zip(words, probs))


def generate_text(predict_fn, seed_indices, n_words, window_size, index_to_word):
    """
    Recursively generate n_words by feeding the model's own top-1 prediction
    back as context at each step. Special tokens are filtered at every step.
    """
    context = list(seed_indices[-(window_size):])
    generated = []
    for _ in range(n_words):
        top_idxs, _ = filtered_predict(predict_fn, context, k=1)
        next_idx = top_idxs[0]
        generated.append(index_to_word.get(next_idx, "<UNK>"))
        context = (context + [next_idx])[-(window_size):]
    return generated


def main():
    parser = argparse.ArgumentParser(
        description="Next-word prediction and text generation using HMM and Elman RNN."
    )
    parser.add_argument("--seed", required=True, help="Seed text for prediction")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top predictions")
    parser.add_argument("--generate", type=int, default=0, help="Words to generate after seed")
    parser.add_argument("--seq_len", type=int, default=10,
                        help="seq_len of models to load (4 or 10, default 10)")
    args = parser.parse_args()

    seq_len = args.seq_len
    vocab, _, _ = load_artifacts(seq_len)
    index_to_word = get_index_to_word(vocab)

    # Encode seed
    seed_indices = hmm_encode_seed(args.seed, vocab)

    # Load all 4 models for this seq_len
    hmm_small, _ = hmm_load_model(f"hmm_small_seq{seq_len}")
    hmm_large, _ = hmm_load_model(f"hmm_large_seq{seq_len}")

    rnn_small_meta_path = os.path.join(RESULTS_DIR, f"rnn_small_seq{seq_len}_meta.pkl")
    with open(rnn_small_meta_path, "rb") as f:
        rnn_small_meta = pickle.load(f)
    rnn_large_meta_path = os.path.join(RESULTS_DIR, f"rnn_large_seq{seq_len}_meta.pkl")
    with open(rnn_large_meta_path, "rb") as f:
        rnn_large_meta = pickle.load(f)

    rnn_small, _ = rnn_load_model(
        f"rnn_small_seq{seq_len}",
        rnn_small_meta["vocab_size"],
        rnn_small_meta["hidden_size"]
    )
    rnn_large, _ = rnn_load_model(
        f"rnn_large_seq{seq_len}",
        rnn_large_meta["vocab_size"],
        rnn_large_meta["hidden_size"]
    )

    # window_size for generation context = seq_len - 1 (context tokens, not counting target)
    window = seq_len - 1

    models = [
        (f"HMM ( 5 states, seq{seq_len})", lambda ctx, k, m=hmm_small: hmm_predict_with_probs(m, ctx, k)),
        (f"HMM (15 states, seq{seq_len})", lambda ctx, k, m=hmm_large: hmm_predict_with_probs(m, ctx, k)),
        (f"RNN (h= 32,     seq{seq_len})", lambda ctx, k, m=rnn_small: rnn_predict_with_probs(m, ctx, k)),
        (f"RNN (h= 64,     seq{seq_len})", lambda ctx, k, m=rnn_large: rnn_predict_with_probs(m, ctx, k)),
    ]

    print("=" * 70)
    print(f'Seed: "{args.seed}"')
    print(f"Context window: seq_len={seq_len} | Top-K={args.top_k}" +
          (f" | Generating {args.generate} words" if args.generate > 0 else ""))
    print("=" * 70)

    # Next-word predictions with probabilities
    print(f"\n[Next-Word Prediction -- Top {args.top_k}]")
    col = 26
    print(f"{'Model':<{col}}| Predictions (Bayesian confidence)")
    print("-" * col + "+" + "-" * (70 - col - 1))
    for label, predict_fn in models:
        try:
            top_idxs, probs = filtered_predict(predict_fn, seed_indices, args.top_k)
            words = [index_to_word.get(i, "<UNK>") for i in top_idxs]
            print(f"{label:<{col}}| {format_predictions(words, probs)}")
        except Exception as e:
            print(f"{label:<{col}}| ERROR: {e}")

    # Continuous generation
    if args.generate > 0:
        print(f"\n[Continuous Generation -- {args.generate} words appended]")
        print(f"{'Model':<{col}}| Generated continuation")
        print("-" * col + "+" + "-" * (70 - col - 1))
        for label, predict_fn in models:
            try:
                gen = generate_text(predict_fn, seed_indices, args.generate, window, index_to_word)
                print(f"{label:<{col}}| \"{args.seed} {' '.join(gen)}\"")
            except Exception as e:
                print(f"{label:<{col}}| ERROR: {e}")


if __name__ == "__main__":
    main()
