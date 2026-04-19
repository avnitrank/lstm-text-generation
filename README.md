# LSTM Text Generation (Shakespeare)

Character-level LSTM that learns to write Shakespeare, trained in
TensorFlow / Keras. Given a short seed string it generates new text one
character at a time using temperature-sampled decoding.

## Project layout

```
.
├── requirements.txt
├── src/
│   ├── preprocess.py     # download, clean, tokenize, build sequences
│   ├── model.py          # baseline & deep LSTM factories
│   ├── train.py          # training loop with ModelCheckpoint + EarlyStopping
│   └── generate.py       # temperature-sampled generation from a seed
├── notebooks/
│   └── experiments.ipynb # bonus: 1-layer vs 2-layer comparison
└── artifacts/            # (created on first run) saved model, tokenizer, history
```

## Dataset

Tiny Shakespeare (~1.1 MB plaintext), hosted by TensorFlow:
<https://storage.googleapis.com/download.tensorflow.org/data/shakespeare.txt>

It downloads automatically on the first `train.py` run via
`tf.keras.utils.get_file`, so no manual step is required. (Original source:
Project Gutenberg — Complete Works of William Shakespeare.)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train

Baseline (1-layer LSTM, CPU-friendly, ~15–20 min full run):

```bash
python -m src.train
```

Smoke test (2 epochs, a few minutes):

```bash
python -m src.train --epochs 2
```

Deep variant for the bonus comparison:

```bash
python -m src.train --architecture deep --model-name model_deep.keras
```

Useful flags: `--seq-len`, `--step`, `--batch-size`, `--epochs`,
`--lstm-units`, `--dropout`, `--learning-rate`, `--patience`.

Training writes:

- `artifacts/model_<architecture>.keras` — best checkpoint by `val_loss`
- `artifacts/tokenizer.pkl` — char ↔ id maps + sequence length
- `artifacts/history_<architecture>.json` — per-epoch train/val loss & accuracy

## Generate

```bash
python -m src.generate --seed "romeo:" --length 400 --temperature 0.8
python -m src.generate --seed "to be, or not" --length 500 --temperature 0.5
python -m src.generate --seed "king henry:" --length 400 --temperature 1.0
```

Temperature `τ` controls the sharpness of the softmax at sampling time:

- `τ ≈ 0.2` — very conservative, repetitive, "safe" output
- `τ ≈ 0.5–0.8` — usually the sweet spot: coherent Shakespeare-ish dialogue
- `τ ≈ 1.0+` — more diverse but noisier, more invented words

## Design notes

- **Character-level** over word-level: the corpus is small (~1 MB), so a
  ~65-character vocabulary keeps the softmax cheap, trains fast on CPU,
  and avoids the OOV problem that plagues word-level models on this
  scale.
- **`sparse_categorical_crossentropy`** — keeps targets as plain int32
  ids, avoiding a one-hot blow-up over the ~300k training windows.
- **Sliding-window stride 3** (not 1): gives ~300k training examples
  from 1 MB of text, which is enough to learn Shakespeare-style
  structure without 3× the training time a stride of 1 would cost.
- **Temperature sampling** (not greedy argmax): argmax decoding on a
  char-LSTM falls into repetition loops like `the the the …`. Sampling
  from the scaled softmax produces varied-but-coherent text.

## Bonus: architecture comparison

[notebooks/experiments.ipynb](notebooks/experiments.ipynb) trains the
baseline (1-layer LSTM 256) and the deep variant (2-layer LSTM 256→256)
on the same data with matched hyperparameters, and reports:

1. Validation loss over epochs.
2. Qualitative samples from each at τ ∈ {0.5, 0.8, 1.0}.

Typical observation: the deep model reaches a lower validation loss
given enough epochs but trains ~1.8× slower per epoch; on a CPU budget,
the baseline often ends up producing better samples in the same
wall-clock time.

## Sample outputs

Populate after training (run the three `generate.py` commands above and
paste the outputs here).

```
seed: "romeo:"         temperature=0.8
---
<paste generated text here>

seed: "to be, or not"   temperature=0.5
---
<paste generated text here>

seed: "king henry:"     temperature=1.0
---
<paste generated text here>
```
