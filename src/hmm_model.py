"""
hmm_model.py — Hidden Markov Model for next-word prediction.

Parameters notation per course syllabus: theta = (A, B, pi)
  A = transition matrix      (n_states, n_states)
  B = emission probabilities  (n_states, vocab_size)
  pi = initial state probs    (n_states,)

Uses hmmlearn.hmm.CategoricalHMM.
"""

import os
import sys
import pickle
import time

import numpy as np

# Allow imports from the same src/ directory
sys.path.insert(0, os.path.dirname(__file__))

from data_prep import load_artifacts, get_index_to_word

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR = os.path.dirname(__file__)
PROJECT_DIR = os.path.join(SRC_DIR, "..")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def encode_seed(seed_str: str, vocab: dict) -> list:
    """
    Tokenize and encode a seed string using the vocabulary.
    Returns a list of integer indices. Unknown words map to <UNK>=1.
    Raises ValueError if the encoded list is empty.
    """
    import re
    seed_str = seed_str.lower()
    seed_str = re.sub(r"[^a-z' ]", " ", seed_str)
    seed_str = re.sub(r"\s+", " ", seed_str).strip()
    tokens = seed_str.split()
    unk_idx = 1
    encoded = [vocab.get(tok, unk_idx) for tok in tokens]
    if not encoded:
        raise ValueError(f"Seed string '{seed_str}' encodes to empty list.")
    return encoded


def load_model(name: str):
    """
    Load a saved HMM model by name (e.g. 'hmm_small_seq10').
    Returns (model, meta_dict).
    """
    _ensure_results_dir()
    model_path = os.path.join(RESULTS_DIR, f"{name}.pkl")
    meta_path = os.path.join(RESULTS_DIR, f"{name}_meta.pkl")

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return model, meta


def save_model(model, name: str, elapsed: float) -> None:
    """Save HMM model and metadata to results/."""
    _ensure_results_dir()
    model_path = os.path.join(RESULTS_DIR, f"{name}.pkl")
    meta_path = os.path.join(RESULTS_DIR, f"{name}_meta.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"[hmm_model] Model saved to {model_path}")

    meta = {
        "name": name,
        "n_components": model.n_components,
        "vocab_size": model.emissionprob_.shape[1],
        "training_time_sec": elapsed,
    }
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"[hmm_model] Metadata saved to {meta_path}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_hmm(train_sequences: np.ndarray, n_components: int, vocab_size: int):
    """
    Train a CategoricalHMM on the training sequences.

    hmmlearn requires:
      X      : (total_tokens, 1) int array
      lengths: list of sequence lengths

    Model parameters: theta = (A, B, pi)
      A  (transmat_)       — transition matrix
      B  (emissionprob_)   — emission probability matrix
      pi (startprob_)      — initial state distribution
    """
    from hmmlearn.hmm import CategoricalHMM  # type: ignore

    print(f"[hmm_model] Training CategoricalHMM with n_components={n_components} ...")
    N, seq_len = train_sequences.shape
    print(f"[hmm_model] Full dataset: {N:,} sequences x {seq_len} tokens (no subsampling)")

    # Reshape: (N, seq_len) -> (N*seq_len, 1)
    X = train_sequences.reshape(-1, 1).astype(np.int32)
    lengths = [seq_len] * N

    model = CategoricalHMM(
        n_components=n_components,
        n_iter=100,
        tol=1e-4,
        random_state=42,
        verbose=True,   # shows Baum-Welch iteration progress
    )

    # hmmlearn >= 0.3 requires n_features to be set for CategoricalHMM
    try:
        model.n_features = vocab_size
    except AttributeError:
        pass

    t0 = time.perf_counter()
    model.fit(X, lengths)
    elapsed = time.perf_counter() - t0

    print(f"[hmm_model] Training done in {elapsed:.2f}s. "
          f"Log-likelihood: {model.score(X, lengths):.2f}")

    # Verify parameter shapes — theta = (A, B, pi)
    A = model.transmat_         # theta component A: (n_states, n_states)
    B = model.emissionprob_     # theta component B: (n_states, vocab_size)
    pi = model.startprob_       # theta component pi: (n_states,)
    print(f"[hmm_model] theta=(A,B,pi) shapes: A={A.shape}, B={B.shape}, pi={pi.shape}")

    return model, elapsed


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def hmm_predict_top_k(model, context_indices: list, k: int = 5) -> list:
    """
    Predict the next word distribution given a context sequence.

    Prediction logic per course syllabus:
      1. gamma = model.predict_proba(obs)       shape (T, n_states)
      2. gamma_T = gamma[-1]                    posterior at last timestep T
      3. state_T1 = gamma_T @ A                 predicted state dist at T+1 (transition first)
      4. p_next = state_T1 @ B                  word distribution (emission second)
      5. Return top-K indices
    """
    A = model.transmat_       # theta component A: (n_states, n_states)
    B = model.emissionprob_   # theta component B: (n_states, vocab_size)

    obs = np.array(context_indices, dtype=np.int32).reshape(-1, 1)
    gamma = model.predict_proba(obs)    # (T, n_states) — forward-backward posteriors
    gamma_T = gamma[-1]                  # posterior at last observed position T
    state_T1 = gamma_T @ A              # predicted state distribution at T+1
    p_next = state_T1 @ B               # word probability distribution

    top_k_indices = np.argsort(p_next)[::-1][:k].tolist()
    return top_k_indices


def hmm_predict_with_probs(model, context_indices, k=5):
    """
    Returns (top_k_indices, probabilities) following the course syllabus prediction:
      gamma_T @ A (transition first) -> state_T1 @ B (emission second)
    """
    A = model.transmat_       # theta component A: (n_states, n_states)
    B = model.emissionprob_   # theta component B: (n_states, vocab_size)
    obs = np.array(context_indices, dtype=np.int32).reshape(-1, 1)
    gamma = model.predict_proba(obs)    # (T, n_states) — forward-backward posteriors
    gamma_T = gamma[-1]                  # posterior at last observed position T
    state_T1 = gamma_T @ A              # predicted state distribution at T+1
    p_next = state_T1 @ B               # word probability distribution
    top_k_indices = np.argsort(p_next)[::-1][:k].tolist()
    probs = [float(p_next[i]) for i in top_k_indices]
    return top_k_indices, probs


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def hmm_perplexity(model, sequences: np.ndarray) -> float:
    """
    Compute perplexity of the HMM on a set of sequences.
    Perplexity = exp(-avg log-likelihood per token).
    """
    N, seq_len = sequences.shape
    X = sequences.reshape(-1, 1).astype(np.int32)
    lengths = [seq_len] * N

    total_log_prob = model.score(X, lengths)  # total log-likelihood
    n_tokens = N * seq_len
    avg_log_prob = total_log_prob / n_tokens
    perplexity = np.exp(-avg_log_prob)
    return float(perplexity)


def hmm_top_k_accuracy(model, sequences: np.ndarray, k: int = 5,
                        max_samples: int = 500) -> float:
    """
    Compute top-K accuracy: fraction of samples where the true next word
    is in the model's top-K predictions.

    Uses the first seq_len-1 tokens as context, predicts the last token.
    """
    if len(sequences) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(sequences), size=max_samples, replace=False)
        sequences = sequences[idx]

    correct = 0
    for row in sequences:
        context = row[:-1].tolist()
        target = int(row[-1])
        try:
            top_k = hmm_predict_top_k(model, context, k=k)
            if target in top_k:
                correct += 1
        except Exception:
            pass

    accuracy = correct / len(sequences)
    return accuracy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    _ensure_results_dir()

    SEQ_LENS = [4, 10]
    HMM_CONFIGS = [("hmm_small", 5), ("hmm_large", 15)]

    for seq_len in SEQ_LENS:
        print(f"\n[hmm_model] ===== Loading artifacts for seq_len={seq_len} =====")
        vocab, train_sequences, _ = load_artifacts(seq_len)
        vocab_size = len(vocab)
        print(f"[hmm_model] seq_len={seq_len}: {len(train_sequences):,} training sequences "
              f"(full dataset, no capping) | vocab_size={vocab_size}")

        for cfg_name, n_components in HMM_CONFIGS:
            name = f"{cfg_name}_seq{seq_len}"
            print(f"\n[hmm_model] === Training {name} (n_components={n_components}) ===")
            model, elapsed = train_hmm(train_sequences, n_components, vocab_size)
            save_model(model, name, elapsed)

            # Quick validation check
            val_ppl = hmm_perplexity(model, train_sequences[:100])
            print(f"[hmm_model] Train perplexity (100 samples): {val_ppl:.2f}")

    print("\n[hmm_model] All HMM models trained and saved successfully.")


if __name__ == "__main__":
    main()
