"""
data_prep.py — Data preparation pipeline for the Crypto Autocomplete project.

Steps:
  1. Download (or generate) a small financial/crypto text corpus.
  2. Clean and word-tokenize the sentences.
  3. Build a vocabulary of the top VOCAB_SIZE most-frequent tokens.
  4. Encode sentences as integer sequences.
  5. Create sliding-window (input, target) pairs of length SEQ_LEN.
  6. Split 80/20 into train / validation sets.
  7. Persist vocab.pkl, train_sequences.npy, val_sequences.npy to data/processed/.

Usage:
  python src/data_prep.py
  python src/data_prep.py --seq_len 8 --vocab_size 1500
"""

import argparse
import os
import pickle
import re
import time
from collections import Counter

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

DEFAULT_SEQ_LEN = 10      # context window (number of tokens per sample)
DEFAULT_VOCAB_SIZE = 2000 # top-N words kept; rest mapped to <UNK>
TRAIN_RATIO = 0.80
RANDOM_SEED = 42

SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1}


# ---------------------------------------------------------------------------
# 1. Data acquisition
# ---------------------------------------------------------------------------

def download_financial_phrasebank() -> list[str]:
    """
    Download the 'financial_phrasebank' dataset from HuggingFace (sentences_allagree
    split — highest quality subset, ~2,264 sentences).

    Returns a list of raw sentence strings.
    Raises ImportError if `datasets` is not installed.
    """
    from datasets import load_dataset  # type: ignore

    print("[data_prep] Downloading financial_phrasebank from HuggingFace ...")
    ds = load_dataset("financial_phrasebank", "sentences_allagree", trust_remote_code=True)
    sentences = [row["sentence"] for row in ds["train"]]
    print(f"[data_prep] Downloaded {len(sentences)} sentences.")
    return sentences


def generate_dummy_corpus() -> list[str]:
    """
    Offline fallback: returns ~500 hand-crafted financial/crypto sentences so
    the entire pipeline can run without an internet connection.
    """
    print("[data_prep] Using offline dummy corpus (no internet required).")
    templates = [
        "the price of bitcoin has surged to a new all time high",
        "ethereum dropped sharply after the federal reserve announcement",
        "investors are watching cryptocurrency markets closely this week",
        "the stock market rallied on positive inflation data",
        "bitcoin miners are facing increased competition and lower margins",
        "the sec rejected the latest bitcoin etf application",
        "crypto trading volumes hit a record high on major exchanges",
        "blockchain technology is transforming the global financial system",
        "the us dollar weakened against major currencies today",
        "ripple labs is fighting a lengthy legal battle with the sec",
        "bitcoin reached its highest price in over six months",
        "institutional investors continue to increase their crypto holdings",
        "ethereum gas fees have dropped significantly after the upgrade",
        "the crypto market cap surpassed two trillion dollars again",
        "bitcoin dominance rose as altcoins saw heavy selling pressure",
        "the central bank is exploring the launch of a digital currency",
        "analysts predict bitcoin could reach one hundred thousand dollars",
        "a major hack drained millions from a decentralised finance protocol",
        "stablecoin usage is growing rapidly in emerging markets",
        "the latest earnings report showed strong revenue growth",
        "hedge funds increased their short positions on tech stocks",
        "commodity prices fell amid concerns about global recession",
        "the interest rate decision is expected later this week",
        "oil prices climbed on supply cut announcements by opec",
        "gold prices rose as investors sought safe haven assets",
        "the unemployment rate came in lower than expected",
        "consumer confidence index reached its highest level this year",
        "inflation is showing signs of cooling according to new data",
        "the treasury yield curve inverted for the third time this year",
        "tech stocks led the market higher during afternoon trading",
    ]
    corpus = []
    for i in range(500):
        corpus.append(templates[i % len(templates)])
    return corpus


def load_raw_corpus() -> list[str]:
    """
    Attempt to download the HuggingFace dataset; fall back to the dummy corpus
    if `datasets` is not installed or any network error occurs.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    cache_path = os.path.join(RAW_DIR, "corpus.txt")

    if os.path.exists(cache_path):
        print(f"[data_prep] Loading cached corpus from {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    try:
        sentences = download_financial_phrasebank()
    except Exception as exc:
        print(f"[data_prep] Could not download dataset ({exc}). Using dummy corpus.")
        sentences = generate_dummy_corpus()

    with open(cache_path, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")
    print(f"[data_prep] Raw corpus saved to {cache_path}")
    return sentences


# ---------------------------------------------------------------------------
# 2. Text cleaning and tokenisation
# ---------------------------------------------------------------------------

def clean_and_tokenize(sentence: str) -> list[str]:
    """
    Lowercase, remove non-alphabetic characters (keep apostrophes), split on
    whitespace.  Returns a list of word tokens.
    """
    sentence = sentence.lower()
    sentence = re.sub(r"[^a-z' ]", " ", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    return sentence.split()


def tokenize_corpus(sentences: list[str]) -> list[list[str]]:
    """Apply clean_and_tokenize to every sentence, drop empty results."""
    tokenized = [clean_and_tokenize(s) for s in sentences]
    return [t for t in tokenized if len(t) > 1]


# ---------------------------------------------------------------------------
# 3. Vocabulary construction
# ---------------------------------------------------------------------------

def build_vocabulary(tokenized_sentences: list[list[str]],
                     vocab_size: int) -> dict[str, int]:
    """
    Build a word → index mapping.

    Reserved indices:
      0 → <PAD>   (padding token)
      1 → <UNK>   (unknown / out-of-vocabulary token)
    The top `vocab_size` most frequent words occupy indices 2 … vocab_size+1.
    """
    counter: Counter = Counter()
    for tokens in tokenized_sentences:
        counter.update(tokens)

    vocab = dict(SPECIAL_TOKENS)  # {<PAD>: 0, <UNK>: 1}
    for word, _ in counter.most_common(vocab_size):
        vocab[word] = len(vocab)

    print(f"[data_prep] Vocabulary size: {len(vocab)} tokens "
          f"(including 2 special tokens, top-{vocab_size} words).")
    return vocab


# ---------------------------------------------------------------------------
# 4. Sequence encoding and sliding-window construction
# ---------------------------------------------------------------------------

def encode_sentence(tokens: list[str], vocab: dict[str, int]) -> list[int]:
    """Map tokens to integer indices; unknown words → <UNK> index (1)."""
    unk_idx = SPECIAL_TOKENS["<UNK>"]
    return [vocab.get(tok, unk_idx) for tok in tokens]


def build_sequences(tokenized_sentences: list[list[str]],
                    vocab: dict[str, int],
                    seq_len: int) -> np.ndarray:
    """
    Build sliding-window sequences of fixed length `seq_len`.

    Each row of the returned array is one training sample:
      columns 0 … seq_len-2  → input context (seq_len-1 tokens)
      column  seq_len-1       → target (next token to predict)

    Shape: (N, seq_len)  dtype: int32
    """
    rows = []
    for tokens in tokenized_sentences:
        indices = encode_sentence(tokens, vocab)
        for start in range(len(indices) - seq_len + 1):
            rows.append(indices[start: start + seq_len])

    sequences = np.array(rows, dtype=np.int32)
    print(f"[data_prep] Created {len(sequences):,} sliding-window sequences "
          f"(seq_len={seq_len}).")
    return sequences


# ---------------------------------------------------------------------------
# 5. Train / validation split
# ---------------------------------------------------------------------------

def train_val_split(sequences: np.ndarray,
                    train_ratio: float = TRAIN_RATIO,
                    seed: int = RANDOM_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle and split sequences into train and validation sets."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(sequences))
    split = int(len(sequences) * train_ratio)
    train = sequences[idx[:split]]
    val = sequences[idx[split:]]
    print(f"[data_prep] Train samples: {len(train):,} | Val samples: {len(val):,}")
    return train, val


# ---------------------------------------------------------------------------
# 6. Persistence
# ---------------------------------------------------------------------------

def save_artifacts(vocab: dict[str, int],
                   train_sequences: np.ndarray,
                   val_sequences: np.ndarray) -> None:
    """Save vocab.pkl, train_sequences.npy, and val_sequences.npy to PROCESSED_DIR."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    vocab_path = os.path.join(PROCESSED_DIR, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)

    train_path = os.path.join(PROCESSED_DIR, "train_sequences.npy")
    np.save(train_path, train_sequences)

    val_path = os.path.join(PROCESSED_DIR, "val_sequences.npy")
    np.save(val_path, val_sequences)

    print(f"[data_prep] Artifacts saved to {PROCESSED_DIR}/")
    print(f"  vocab.pkl            ({len(vocab)} tokens)")
    print(f"  train_sequences.npy  ({len(train_sequences):,} rows × {train_sequences.shape[1]} cols)")
    print(f"  val_sequences.npy    ({len(val_sequences):,} rows × {val_sequences.shape[1]} cols)")


# ---------------------------------------------------------------------------
# 7. Helper: load persisted artifacts (used by model scripts)
# ---------------------------------------------------------------------------

def load_artifacts(processed_dir: str = PROCESSED_DIR
                   ) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """
    Load and return (vocab, train_sequences, val_sequences).
    Call this from hmm_model.py, rnn_model.py, and evaluate.py.
    """
    with open(os.path.join(processed_dir, "vocab.pkl"), "rb") as f:
        vocab = pickle.load(f)
    train_sequences = np.load(os.path.join(processed_dir, "train_sequences.npy"))
    val_sequences = np.load(os.path.join(processed_dir, "val_sequences.npy"))
    return vocab, train_sequences, val_sequences


def get_index_to_word(vocab: dict[str, int]) -> dict[int, str]:
    """Invert the vocab dict: index → word."""
    return {idx: word for word, idx in vocab.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(seq_len: int = DEFAULT_SEQ_LEN,
         vocab_size: int = DEFAULT_VOCAB_SIZE) -> None:
    t0 = time.perf_counter()

    sentences = load_raw_corpus()
    tokenized = tokenize_corpus(sentences)
    vocab = build_vocabulary(tokenized, vocab_size)
    sequences = build_sequences(tokenized, vocab, seq_len)
    train_seqs, val_seqs = train_val_split(sequences)
    save_artifacts(vocab, train_seqs, val_seqs)

    elapsed = time.perf_counter() - t0
    print(f"[data_prep] Done in {elapsed:.2f}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare crypto/financial text corpus for HMM and RNN training."
    )
    parser.add_argument(
        "--seq_len", type=int, default=DEFAULT_SEQ_LEN,
        help=f"Sliding-window length (default: {DEFAULT_SEQ_LEN})"
    )
    parser.add_argument(
        "--vocab_size", type=int, default=DEFAULT_VOCAB_SIZE,
        help=f"Maximum vocabulary size (default: {DEFAULT_VOCAB_SIZE})"
    )
    args = parser.parse_args()
    main(seq_len=args.seq_len, vocab_size=args.vocab_size)