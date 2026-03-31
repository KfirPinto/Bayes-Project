"""
rnn_model.py — Elman RNN for crypto next-word prediction.

Elman Architecture equations:
  h_t = σ_h(W_h·x_t + U_h·h_{t-1} + b_h)
  y_t = σ_y(W_y·h_t + b_y)

Uses PyTorch nn.RNN (which implements the Elman architecture).
"""

import os
import sys
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Allow imports from the same src/ directory
sys.path.insert(0, os.path.dirname(__file__))

from data_prep import load_artifacts, get_index_to_word, PROCESSED_DIR

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR = os.path.dirname(__file__)
PROJECT_DIR = os.path.join(SRC_DIR, "..")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")


# ---------------------------------------------------------------------------
# Model definition — Elman RNN Architecture
# ---------------------------------------------------------------------------

class ElmanRNN(nn.Module):
    """
    Elman RNN for next-word prediction.

    Architecture:
      Embedding(vocab_size, embed_dim)
      RNN(embed_dim, hidden_size, batch_first=True)   ← Elman arch
      Linear(hidden_size, vocab_size)
      LogSoftmax(dim=-1)

    Elman equations:
      h_t = σ_h(W_h·x_t + U_h·h_{t-1} + b_h)
      y_t = σ_y(W_y·h_t + b_y)
    """

    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_size: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # nn.RNN implements Elman architecture: h_t = tanh(W_h·x_t + U_h·h_{t-1} + b_h)
        self.rnn = nn.RNN(embed_dim, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x, hidden=None):
        """
        x: (batch, seq_len) LongTensor
        Returns: (batch, seq_len, vocab_size) log-probability tensor
        """
        emb = self.embedding(x)                  # (batch, seq_len, embed_dim)
        out, hidden = self.rnn(emb, hidden)       # (batch, seq_len, hidden_size)
        logits = self.fc(out)                     # (batch, seq_len, vocab_size)
        log_probs = self.log_softmax(logits)      # (batch, seq_len, vocab_size)
        return log_probs, hidden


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


def load_model(name: str, vocab_size: int = None):
    """
    Load a saved RNN model by name (e.g. 'rnn_small' or 'rnn_large').
    Returns (model, meta_dict).
    """
    _ensure_results_dir()
    model_path = os.path.join(RESULTS_DIR, f"{name}.pth")
    meta_path = os.path.join(RESULTS_DIR, f"{name}_meta.pkl")

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    if vocab_size is None:
        vocab_size = meta["vocab_size"]

    model = ElmanRNN(
        vocab_size=vocab_size,
        embed_dim=64,
        hidden_size=meta["hidden_size"],
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model, meta


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_rnn(train_sequences: np.ndarray, vocab_size: int,
              hidden_size: int, epochs: int = 20, batch_size: int = 64,
              lr: float = 1e-3):
    """
    Train an Elman RNN on the training sequences.

    Input/target layout:
      input_seq = sequences[:, :-1]   shape (batch, seq_len-1=9)
      targets   = sequences[:, 1:]    shape (batch, seq_len-1=9) → flatten to (batch*9,)
      model output shape: (batch, 9, vocab_size) → reshape (batch*9, vocab_size)
    """
    print(f"[rnn_model] Training ElmanRNN with hidden_size={hidden_size} ...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[rnn_model] Using device: {device}")

    # Prepare tensors
    seqs = torch.tensor(train_sequences, dtype=torch.long)
    input_seqs = seqs[:, :-1]    # (N, 9)
    targets = seqs[:, 1:]        # (N, 9)

    dataset = TensorDataset(input_seqs, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ElmanRNN(vocab_size=vocab_size, embed_dim=64, hidden_size=hidden_size)
    model.to(device)

    criterion = nn.NLLLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            log_probs, _ = model(batch_x)  # (batch, seq_len-1, vocab_size)

            # Reshape for NLLLoss
            batch_size_actual = batch_x.size(0)
            seq_len = batch_x.size(1)
            log_probs_flat = log_probs.reshape(batch_size_actual * seq_len, vocab_size)
            targets_flat = batch_y.reshape(batch_size_actual * seq_len)

            loss = criterion(log_probs_flat, targets_flat)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        if epoch % 5 == 0 or epoch == 1:
            print(f"[rnn_model]   Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f}")

    elapsed = time.perf_counter() - t0
    print(f"[rnn_model] Training done in {elapsed:.2f}s.")
    model.eval()
    model.to("cpu")
    return model, elapsed


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def rnn_predict_top_k(model, context_indices: list, k: int = 5) -> list:
    """
    Predict the next word given a context sequence.
    Uses the last timestep's log-prob output, then argmax top-K.
    """
    model.eval()
    with torch.no_grad():
        x = torch.tensor(context_indices, dtype=torch.long).unsqueeze(0)  # (1, T)
        log_probs, _ = model(x)   # (1, T, vocab_size)
        last_log_probs = log_probs[0, -1, :]   # (vocab_size,)
        top_k_indices = torch.topk(last_log_probs, k).indices.tolist()
    return top_k_indices


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def rnn_perplexity(model, sequences: np.ndarray, vocab_size: int) -> float:
    """
    Compute perplexity of the RNN on a set of sequences.
    Perplexity = exp(avg NLLLoss).
    """
    model.eval()
    criterion = nn.NLLLoss(reduction="sum")

    seqs = torch.tensor(sequences, dtype=torch.long)
    input_seqs = seqs[:, :-1]    # (N, 9)
    targets = seqs[:, 1:]        # (N, 9)

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        loader = DataLoader(
            TensorDataset(input_seqs, targets),
            batch_size=256,
            shuffle=False,
        )
        for batch_x, batch_y in loader:
            log_probs, _ = model(batch_x)   # (batch, seq_len-1, vocab_size)
            b, s, v = log_probs.shape
            log_probs_flat = log_probs.reshape(b * s, v)
            targets_flat = batch_y.reshape(b * s)
            loss = criterion(log_probs_flat, targets_flat)
            total_loss += loss.item()
            total_tokens += b * s

    avg_nll = total_loss / total_tokens
    perplexity = np.exp(avg_nll)
    return float(perplexity)


def rnn_top_k_accuracy(model, sequences: np.ndarray, k: int = 5,
                        max_samples: int = 500) -> float:
    """
    Compute top-K accuracy on a set of sequences.
    Uses first seq_len-1 tokens as context, predicts the last token.
    """
    if len(sequences) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(sequences), size=max_samples, replace=False)
        sequences = sequences[idx]

    model.eval()
    correct = 0
    with torch.no_grad():
        for row in sequences:
            context = row[:-1].tolist()
            target = int(row[-1])
            try:
                top_k = rnn_predict_top_k(model, context, k=k)
                if target in top_k:
                    correct += 1
            except Exception:
                pass

    return correct / len(sequences)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("[rnn_model] Loading data artifacts ...")
    vocab, train_sequences, val_sequences = load_artifacts()
    vocab_size = len(vocab)
    print(f"[rnn_model] vocab_size={vocab_size}, "
          f"train={train_sequences.shape}, val={val_sequences.shape}")

    _ensure_results_dir()

    configs = [
        ("rnn_small", 32),
        ("rnn_large", 64),
    ]

    for name, hidden_size in configs:
        print(f"\n[rnn_model] === Training {name} (hidden_size={hidden_size}) ===")
        model, elapsed = train_rnn(
            train_sequences, vocab_size, hidden_size,
            epochs=20, batch_size=64
        )

        # Save model weights
        model_path = os.path.join(RESULTS_DIR, f"{name}.pth")
        torch.save(model.state_dict(), model_path)
        print(f"[rnn_model] Model saved to {model_path}")

        # Save metadata
        meta = {
            "name": name,
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "embed_dim": 64,
            "training_time_sec": elapsed,
        }
        meta_path = os.path.join(RESULTS_DIR, f"{name}_meta.pkl")
        with open(meta_path, "wb") as f:
            pickle.dump(meta, f)
        print(f"[rnn_model] Metadata saved to {meta_path}")

        # Quick validation check
        val_ppl = rnn_perplexity(model, val_sequences[:100], vocab_size)
        print(f"[rnn_model] Val perplexity (100 samples): {val_ppl:.2f}")

    print("\n[rnn_model] All RNN models trained and saved successfully.")


if __name__ == "__main__":
    main()
