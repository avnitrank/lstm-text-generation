"""LSTM text-generation model factory.

Two architectures are supported:
    - "baseline": Embedding -> LSTM(256) -> Dropout -> Dense(softmax)
    - "deep":     Embedding -> LSTM(256, return_sequences=True) -> Dropout
                            -> LSTM(256) -> Dropout -> Dense(softmax)

Both use ``sparse_categorical_crossentropy`` so the training targets stay as
integer IDs (avoids one-hot encoding ~300k rows x ~65 classes in memory).
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models


def build_model(
    vocab_size: int,
    seq_len: int,
    architecture: str = "baseline",
    embedding_dim: int = 64,
    lstm_units: int = 256,
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Construct and compile a character-level LSTM model.

    Args:
        vocab_size: Number of unique characters in the corpus.
        seq_len: Fixed input sequence length. Used to set the Embedding input
            shape so ``model.summary()`` shows concrete numbers.
        architecture: "baseline" (1 LSTM layer) or "deep" (2 stacked LSTMs).
        embedding_dim: Size of the learned character embedding.
        lstm_units: Hidden units per LSTM layer.
        dropout: Dropout applied after each LSTM layer.
        learning_rate: Adam learning rate.
    """
    if architecture not in {"baseline", "deep"}:
        raise ValueError(f"Unknown architecture: {architecture!r}")

    inputs = layers.Input(shape=(seq_len,), dtype="int32")
    x = layers.Embedding(input_dim=vocab_size, output_dim=embedding_dim)(inputs)

    if architecture == "baseline":
        x = layers.LSTM(lstm_units)(x)
        x = layers.Dropout(dropout)(x)
    else:  # "deep"
        x = layers.LSTM(lstm_units, return_sequences=True)(x)
        x = layers.Dropout(dropout)(x)
        x = layers.LSTM(lstm_units)(x)
        x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(vocab_size, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=f"lstm_{architecture}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
