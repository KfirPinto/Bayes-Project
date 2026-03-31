"""
data_prep.py — Data preparation pipeline for the Crypto Autocomplete project.

Steps:
  1. Download (or generate) a financial/crypto text corpus (AG News Business).
  2. Clean and word-tokenize the sentences.
  3. Build a vocabulary of the top VOCAB_SIZE most-frequent tokens.
  4. Encode sentences as integer sequences.
  5. Create sliding-window (input, target) pairs of length SEQ_LEN.
  6. Split 80/20 into train / validation sets.
  7. Persist vocab.pkl, train_sequences.npy, val_sequences.npy to
     data/processed/seq{seq_len}/ subdirectories.

Usage:
  python src/data_prep.py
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
PROCESSED_BASE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

DEFAULT_SEQ_LEN = 10       # context window (number of tokens per sample)
DEFAULT_VOCAB_SIZE = 3000  # top-N words kept; rest mapped to <UNK>
TRAIN_RATIO = 0.80
RANDOM_SEED = 42

SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1}


# ---------------------------------------------------------------------------
# 1. Data acquisition
# ---------------------------------------------------------------------------

def download_ag_news_business() -> list:
    from datasets import load_dataset
    print("[data_prep] Downloading AG News dataset from HuggingFace ...")
    ds = load_dataset("ag_news", split="train")
    # Label 2 = Business
    sentences = [row["text"] for row in ds if row["label"] == 2][:15000]
    print(f"[data_prep] Loaded {len(sentences)} Business headlines.")
    return sentences


def generate_dummy_corpus() -> list:
    print("[data_prep] Using offline dummy corpus.")
    templates = [
        "the stock market rallied strongly after positive earnings reports from major technology companies",
        "bitcoin surged to a new record high as institutional investors increased their holdings",
        "the federal reserve raised interest rates by twenty five basis points at the latest meeting",
        "oil prices fell sharply after opec members agreed to increase production quotas",
        "the dow jones industrial average closed up two percent on strong economic data",
        "ethereum network upgrades have significantly reduced transaction fees for users",
        "investors are concerned about rising inflation and its impact on corporate profits",
        "the central bank is considering launching a digital currency to modernize payments",
        "tech giants reported record revenue driven by cloud computing and advertising growth",
        "cryptocurrency trading volumes hit a new high on major exchanges worldwide",
        "the unemployment rate dropped to its lowest level in more than two decades",
        "commodity prices surged as supply chain disruptions continued to affect global markets",
        "hedge funds increased their positions in energy stocks amid rising oil prices",
        "the securities and exchange commission is investigating several crypto exchanges",
        "consumer spending rose sharply in the latest quarter driven by strong wage growth",
        "the nasdaq composite index reached a record high led by semiconductor stocks",
        "bitcoin miners are facing increased competition as the reward halving approaches",
        "the international monetary fund revised its global growth forecast downward",
        "venture capital investment in fintech companies reached a record high this year",
        "the yield on ten year treasury bonds rose to its highest level in fifteen years",
        "artificial intelligence companies attracted billions in investment from major funds",
        "the trade deficit widened as imports surged and exports declined in the quarter",
        "real estate prices continued to rise despite higher mortgage rates nationwide",
        "the bank of england held interest rates steady amid slowing economic growth",
        "gold prices fell as the dollar strengthened and risk appetite improved globally",
        "startup companies in the blockchain sector raised significant venture funding",
        "the consumer price index rose more than expected driven by energy and food costs",
        "major banks reported lower profits as interest margins compressed significantly",
        "renewable energy companies saw their shares rise on new government incentives",
        "the chinese economy grew at its slowest pace in more than three decades",
        "private equity firms are acquiring struggling retail chains at discounted prices",
        "the european central bank signaled it may cut interest rates in the coming months",
        "financial regulators proposed new rules for stablecoin issuers and exchanges",
        "the labor market remained tight with more job openings than available workers",
        "corporate bond spreads widened as investors became more risk averse globally",
        "the japanese yen weakened sharply against the dollar amid policy divergence",
        "emerging market economies face pressure from a stronger dollar and higher rates",
        "initial public offerings rebounded strongly after a period of market volatility",
        "the world bank warned of a global recession if interest rates rise further",
        "digital payment companies saw record transaction volumes during the holiday season",
    ]
    return [templates[i % len(templates)] for i in range(1000)]


def load_raw_corpus() -> list:
    """
    Attempt to download the HuggingFace AG News dataset; fall back to the dummy
    corpus if `datasets` is not installed or any network error occurs.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    cache_path = os.path.join(RAW_DIR, "corpus.txt")

    if os.path.exists(cache_path):
        print(f"[data_prep] Loading cached corpus from {cache_path}")
        lines = []
        with open(cache_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) >= 5000:
            print(f"[data_prep] Cache has {len(lines)} lines — using it.")
            return lines
        else:
            print(f"[data_prep] Cache has only {len(lines)} lines — re-downloading.")

    try:
        sentences = download_ag_news_business()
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

def clean_and_tokenize(sentence: str) -> list:
    """
    Lowercase, remove non-alphabetic characters (keep apostrophes), split on
    whitespace.  Returns a list of word tokens.
    """
    sentence = sentence.lower()
    sentence = re.sub(r"[^a-z' ]", " ", sentence)
    sentence = re.sub(r"\s+", " ", sentence).strip()
    return sentence.split()


def tokenize_corpus(sentences: list) -> list:
    """Apply clean_and_tokenize to every sentence, drop empty results."""
    tokenized = [clean_and_tokenize(s) for s in sentences]
    return [t for t in tokenized if len(t) > 1]


# ---------------------------------------------------------------------------
# 3. Vocabulary construction
# ---------------------------------------------------------------------------

def build_vocabulary(tokenized_sentences: list, vocab_size: int) -> dict:
    """
    Build a word -> index mapping.

    Reserved indices:
      0 -> <PAD>   (padding token)
      1 -> <UNK>   (unknown / out-of-vocabulary token)
    The top `vocab_size` most frequent words occupy indices 2 ... vocab_size+1.
    """
    counter = Counter()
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

def encode_sentence(tokens: list, vocab: dict) -> list:
    """Map tokens to integer indices; unknown words -> <UNK> index (1)."""
    unk_idx = SPECIAL_TOKENS["<UNK>"]
    return [vocab.get(tok, unk_idx) for tok in tokens]


def build_sequences(tokenized_sentences: list, vocab: dict, seq_len: int) -> np.ndarray:
    """
    Build sliding-window sequences of fixed length `seq_len`.

    Each row of the returned array is one training sample:
      columns 0 ... seq_len-2  -> input context (seq_len-1 tokens)
      column  seq_len-1         -> target (next token to predict)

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
                    seed: int = RANDOM_SEED):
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

def save_artifacts(vocab: dict, train_sequences: np.ndarray,
                   val_sequences: np.ndarray, seq_len: int) -> None:
    """Save vocab.pkl, train_sequences.npy, and val_sequences.npy to
    data/processed/seq{seq_len}/."""
    processed_dir = os.path.join(PROCESSED_BASE_DIR, f"seq{seq_len}")
    os.makedirs(processed_dir, exist_ok=True)

    vocab_path = os.path.join(processed_dir, "vocab.pkl")
    with open(vocab_path, "wb") as f:
        pickle.dump(vocab, f)

    train_path = os.path.join(processed_dir, "train_sequences.npy")
    np.save(train_path, train_sequences)

    val_path = os.path.join(processed_dir, "val_sequences.npy")
    np.save(val_path, val_sequences)

    print(f"[data_prep] Artifacts saved to {processed_dir}/")
    print(f"  vocab.pkl            ({len(vocab)} tokens)")
    print(f"  train_sequences.npy  ({len(train_sequences):,} rows x {train_sequences.shape[1]} cols)")
    print(f"  val_sequences.npy    ({len(val_sequences):,} rows x {val_sequences.shape[1]} cols)")


# ---------------------------------------------------------------------------
# 7. Helper: load persisted artifacts (used by model scripts)
# ---------------------------------------------------------------------------

def load_artifacts(seq_len: int = 10, processed_dir: str = None):
    """
    Load and return (vocab, train_sequences, val_sequences).
    Call this from hmm_model.py, rnn_model.py, and evaluate.py.
    """
    if processed_dir is None:
        processed_dir = os.path.join(
            os.path.dirname(__file__), "..", "data", "processed", f"seq{seq_len}"
        )
    with open(os.path.join(processed_dir, "vocab.pkl"), "rb") as f:
        vocab = pickle.load(f)
    train_sequences = np.load(os.path.join(processed_dir, "train_sequences.npy"))
    val_sequences = np.load(os.path.join(processed_dir, "val_sequences.npy"))
    return vocab, train_sequences, val_sequences


def get_index_to_word(vocab: dict) -> dict:
    """Invert the vocab dict: index -> word."""
    return {idx: word for word, idx in vocab.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(vocab_size: int = DEFAULT_VOCAB_SIZE) -> None:
    t0 = time.perf_counter()

    sentences = load_raw_corpus()
    tokenized = tokenize_corpus(sentences)
    vocab = build_vocabulary(tokenized, vocab_size)

    for seq_len in [4, 10]:
        print(f"\n[data_prep] === Processing seq_len={seq_len} ===")
        sequences = build_sequences(tokenized, vocab, seq_len)
        train_seqs, val_seqs = train_val_split(sequences)
        save_artifacts(vocab, train_seqs, val_seqs, seq_len)

    elapsed = time.perf_counter() - t0
    print(f"\n[data_prep] All done in {elapsed:.2f}s.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare AG News Business corpus for HMM and RNN training."
    )
    parser.add_argument(
        "--vocab_size", type=int, default=DEFAULT_VOCAB_SIZE,
        help=f"Maximum vocabulary size (default: {DEFAULT_VOCAB_SIZE})"
    )
    args = parser.parse_args()
    main(vocab_size=args.vocab_size)
