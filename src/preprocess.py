"""Data loading and preprocessing for character-level LSTM text generation.

Pipeline:
    1. Download (or read cached) Shakespeare corpus.
    2. Normalize: lowercase + strip characters outside a small whitelist.
    3. Build a char <-> id vocabulary.
    4. Produce sliding-window (input_seq, next_char) training pairs.
    5. Shuffle + split into train / validation arrays.

The module exposes a single high-level function, ``load_dataset``, that the
training script calls. Lower-level helpers are kept module-private (leading
underscore) so the public surface stays small.
"""

from __future__ import annotations

import os
import pickle
import re
from dataclasses import dataclass

import numpy as np
import tensorflow as tf

# Public dataset — small (~1.1 MB), canonical, hosted by TensorFlow.
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt"

# Whitelisted characters. Everything else is dropped during cleaning.
# Keeping newlines preserves Shakespeare's line structure, which helps the
# model learn dialogue-like formatting ("ROMEO:\n  ...").
_ALLOWED_CHARS = re.compile(r"[^a-z0-9 .,;:!?'\n]")


@dataclass
class Dataset:
    """Container for everything a training run needs."""

    x_train: np.ndarray  # (n_train, seq_len) int32
    y_train: np.ndarray  # (n_train,) int32
    x_val: np.ndarray
    y_val: np.ndarray
    char_to_id: dict[str, int]
    id_to_char: dict[int, str]
    seq_len: int

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_id)


def _download_corpus(cache_dir: str) -> str:
    """Fetch the Shakespeare corpus, caching under ``cache_dir``."""
    os.makedirs(cache_dir, exist_ok=True)
    path = tf.keras.utils.get_file(
        fname="shakespeare.txt",
        origin=DATA_URL,
        cache_dir=cache_dir,
        cache_subdir="",
    )
    return path


def _clean_text(text: str) -> str:
    """Lowercase and strip to the allowed character set."""
    text = text.lower()
    text = _ALLOWED_CHARS.sub("", text)
    # Collapse runs of blank lines — helps reduce trivial "\n\n\n" shortcuts.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _build_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    chars = sorted(set(text))
    char_to_id = {c: i for i, c in enumerate(chars)}
    id_to_char = {i: c for c, i in char_to_id.items()}
    return char_to_id, id_to_char


def _make_sequences(
    encoded: np.ndarray, seq_len: int, step: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window pairs: X[i] = encoded[i:i+seq_len], y[i] = encoded[i+seq_len]."""
    n = (len(encoded) - seq_len - 1) // step + 1
    x = np.empty((n, seq_len), dtype=np.int32)
    y = np.empty((n,), dtype=np.int32)
    for i in range(n):
        start = i * step
        x[i] = encoded[start : start + seq_len]
        y[i] = encoded[start + seq_len]
    return x, y


def load_dataset(
    seq_len: int = 100,
    step: int = 3,
    val_fraction: float = 0.1,
    data_dir: str = "data",
    seed: int = 42,
) -> Dataset:
    """End-to-end preprocessing.

    Args:
        seq_len: Number of input characters the model sees before predicting.
        step: Stride between consecutive windows (smaller = more training pairs
            but more overlap / slower training).
        val_fraction: Fraction of windows held out for validation.
        data_dir: Where to cache the downloaded corpus.
        seed: RNG seed for the train/val shuffle (kept deterministic for
            reproducibility — if two runs disagree, it's the model, not the split).
    """
    path = _download_corpus(data_dir)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    text = _clean_text(raw)
    char_to_id, id_to_char = _build_vocab(text)

    encoded = np.array([char_to_id[c] for c in text], dtype=np.int32)
    x, y = _make_sequences(encoded, seq_len=seq_len, step=step)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    x, y = x[perm], y[perm]

    n_val = int(len(x) * val_fraction)
    x_val, y_val = x[:n_val], y[:n_val]
    x_train, y_train = x[n_val:], y[n_val:]

    return Dataset(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        char_to_id=char_to_id,
        id_to_char=id_to_char,
        seq_len=seq_len,
    )


def save_tokenizer(dataset: Dataset, path: str) -> None:
    """Persist the vocab + seq_len so generate.py can reconstruct them."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(
            {
                "char_to_id": dataset.char_to_id,
                "id_to_char": dataset.id_to_char,
                "seq_len": dataset.seq_len,
            },
            f,
        )


def load_tokenizer(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
