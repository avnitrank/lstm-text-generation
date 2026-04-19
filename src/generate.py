"""Generate text from a trained LSTM checkpoint using temperature sampling.

Usage:
    python -m src.generate --seed "romeo:" --length 400 --temperature 0.8
    python -m src.generate --seed "to be, or not" --length 500 --temperature 0.5

Sampling strategy:
    Argmax decoding on a char-LSTM gets trapped in repetition loops
    ("the the the ..."), so we sample from the softmax distribution scaled by
    a temperature tau:
        p_i ∝ exp(log p_i / tau)
    tau < 1.0 sharpens the distribution (more conservative / repetitive)
    tau > 1.0 flattens it (more diverse / noisier).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import tensorflow as tf

from src.preprocess import load_tokenizer

# A fixed tiny epsilon keeps log(0) from blowing up on zero-probability tokens.
_EPS = 1e-10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text from a trained LSTM.")
    p.add_argument("--seed", default="romeo:", help="Seed text to prime the model.")
    p.add_argument("--length", type=int, default=400, help="Characters to generate.")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--artifacts-dir", default="artifacts")
    p.add_argument("--model-name", default="model_baseline.keras")
    return p.parse_args()


def sample_with_temperature(probs: np.ndarray, temperature: float) -> int:
    """Draw an index from ``probs`` reshaped by ``temperature``."""
    if temperature <= 0:
        # Degenerate case: fall back to greedy argmax.
        return int(np.argmax(probs))
    logits = np.log(probs + _EPS) / temperature
    exp = np.exp(logits - np.max(logits))  # subtract max for numerical stability
    reshaped = exp / np.sum(exp)
    return int(np.random.choice(len(reshaped), p=reshaped))


def _prepare_seed(seed: str, char_to_id: dict[str, int], seq_len: int) -> list[int]:
    """Encode ``seed`` and left-pad/truncate to exactly ``seq_len`` ids.

    Unknown characters (anything outside the training vocab) are skipped
    rather than erroring — the user shouldn't have to know the exact
    character set.
    """
    seed = seed.lower()
    ids = [char_to_id[c] for c in seed if c in char_to_id]
    if not ids:
        # Fallback so the loop has *something* to start from.
        ids = [char_to_id.get(" ", 0)]
    if len(ids) >= seq_len:
        return ids[-seq_len:]
    # Left-pad with spaces (or id 0 if space isn't in the vocab).
    pad_id = char_to_id.get(" ", 0)
    return [pad_id] * (seq_len - len(ids)) + ids


def generate_text(
    model: tf.keras.Model,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    seq_len: int,
    seed: str,
    length: int,
    temperature: float,
) -> str:
    context = _prepare_seed(seed, char_to_id, seq_len)
    generated: list[str] = []

    for _ in range(length):
        x = np.array([context], dtype=np.int32)
        # verbose=0 silences the per-call progress bar from model.predict.
        probs = model.predict(x, verbose=0)[0]
        next_id = sample_with_temperature(probs, temperature)
        generated.append(id_to_char[next_id])
        context = context[1:] + [next_id]

    return seed + "".join(generated)


def main() -> None:
    args = parse_args()

    model_path = os.path.join(args.artifacts_dir, args.model_name)
    tokenizer_path = os.path.join(args.artifacts_dir, "tokenizer.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No model at {model_path}. Run `python -m src.train` first."
        )

    tok = load_tokenizer(tokenizer_path)
    model = tf.keras.models.load_model(model_path)

    output = generate_text(
        model=model,
        char_to_id=tok["char_to_id"],
        id_to_char=tok["id_to_char"],
        seq_len=tok["seq_len"],
        seed=args.seed,
        length=args.length,
        temperature=args.temperature,
    )

    print("-" * 60)
    print(f"seed={args.seed!r}  temperature={args.temperature}  length={args.length}")
    print("-" * 60)
    print(output)


if __name__ == "__main__":
    main()
