"""Train the character-level LSTM and save artifacts.

Usage:
    python -m src.train                       # full run, baseline architecture
    python -m src.train --epochs 2            # quick smoke test
    python -m src.train --architecture deep   # 2-layer LSTM (bonus)
"""

from __future__ import annotations

import argparse
import json
import os

import tensorflow as tf

from src.model import build_model
from src.preprocess import load_dataset, save_tokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an LSTM text generator on Shakespeare.")
    p.add_argument("--seq-len", type=int, default=100)
    p.add_argument("--step", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--architecture", choices=["baseline", "deep"], default="baseline")
    p.add_argument("--embedding-dim", type=int, default=64)
    p.add_argument("--lstm-units", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=3, help="EarlyStopping patience on val_loss.")
    p.add_argument("--artifacts-dir", default="artifacts")
    p.add_argument("--model-name", default=None, help="Override filename for the saved model.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.artifacts_dir, exist_ok=True)

    print(f"[train] loading dataset (seq_len={args.seq_len}, step={args.step})...")
    dataset = load_dataset(seq_len=args.seq_len, step=args.step)
    print(
        f"[train] vocab_size={dataset.vocab_size}  "
        f"train={len(dataset.x_train):,}  val={len(dataset.x_val):,}"
    )

    # Persist the tokenizer up-front so generate.py can run even if training
    # is interrupted (the best-so-far model checkpoint is still usable).
    tokenizer_path = os.path.join(args.artifacts_dir, "tokenizer.pkl")
    save_tokenizer(dataset, tokenizer_path)

    model = build_model(
        vocab_size=dataset.vocab_size,
        seq_len=args.seq_len,
        architecture=args.architecture,
        embedding_dim=args.embedding_dim,
        lstm_units=args.lstm_units,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
    )
    model.summary()

    model_filename = args.model_name or f"model_{args.architecture}.keras"
    model_path = os.path.join(args.artifacts_dir, model_filename)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        dataset.x_train,
        dataset.y_train,
        validation_data=(dataset.x_val, dataset.y_val),
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    history_path = os.path.join(
        args.artifacts_dir, f"history_{args.architecture}.json"
    )
    with open(history_path, "w", encoding="utf-8") as f:
        # Convert numpy floats -> plain floats so json.dump is happy.
        json.dump({k: [float(v) for v in vs] for k, vs in history.history.items()}, f, indent=2)

    print(f"[train] saved model -> {model_path}")
    print(f"[train] saved tokenizer -> {tokenizer_path}")
    print(f"[train] saved history -> {history_path}")


if __name__ == "__main__":
    main()
