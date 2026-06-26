# byteNet — discrete power-of-2 integer CNN on MNIST

A convolutional neural network where **every weight is a 4-bit power of two** (`{0, ±2⁻⁴, …, ±2³}`, 15 values, 4 bits/weight), so every multiply collapses to a **bit-shift**. Trained with **no backprop** — pure discrete search (finite-difference weight nudges + evolutionary k-sweep). CPU only, NumPy.

**Champion: 88.22% MNIST validation accuracy at 2,464 weights.**

| | byteNet | LeNet-5 (float) | Binary NN |
|---|---|---|---|
| weights | 4-bit pow-2 | float32 | 1-bit (±1) |
| multiply | shift | FMA | XNOR+popcount |
| training | **no backprop** (discrete search) | backprop | backprop (STE) |
| params | 2,464 | ~60,000 | 10k–100k |
| MNIST | **88.22%** | ~99.2% | ~98–99% |

The accuracy gap to SOTA is the cost of the constraints — 4-bit discrete weights and zero gradients. The point of this repo is the architecture + training method, not chasing the MNIST leaderboard.

## What's here

A **36-config architecture sweep** (73 min on one CPU). One finite-diff + k-sweep engine, parameterized into a `Net` class, swept across 3 dims:

- **kernel size** ∈ {3, 4, 5}
- **dense width** ∈ {2, 4, 9, 16}
- **readout** ∈ {direct, h4, h9}

Conv backbone (constant): 4 fixed stroke detectors — vertical line, horizontal line, two diagonals — stride 2, per-branch trainable integer gain `k`.

```
image  ──conv(V/H/diag\/diag/, stride 2)──►  4×[SP features]
                                              │ per-branch dense (SP→dw), gain k
                                              ▼
                                      concat [4·dw]  ──readout──►  10 logits
```

## Results — top 10

| rank | config | params | val% | time |
|---|---|---|---|---|
| **1** | **k5_d4_direct** | **2,464** | **88.22** | 140s |
| 2 | k5_d16_h9 | 9,882 | 87.87 | 173s |
| 3 | k5_d2_direct | 1,232 | 87.68 | 140s |
| 4 | k5_d16_direct | 9,856 | 87.13 | — |
| 5 | k5_d9_direct | 5,544 | 86.90 | 180s |
| 6 | k4_d9_direct | 6,444 | 86.85 | 150s |
| 7 | k3_d9_direct | 6,444 | 86.82 | 105s |
| 8 | k4_d4_direct | 2,864 | 86.73 | 121s |
| 9 | k3_d4_direct | 2,864 | 86.38 | 81s |
| 10 | k4_d16_direct | 11,456 | 86.32 | 159s |

Full 36-config table in [`results.csv`](results.csv). Visualization in [`sweep-analysis.png`](sweep-analysis.png) (heatmaps, confusion matrix, params-vs-acc, per-class recall).

## Three findings from the grid

1. **Direct readout crushes hidden layers.** Top 9 configs are all `direct`. Adding a hidden layer (`h4`/`h9`) *always* hurt — up to −13pp (k5_d9: h4=73.9% vs direct=86.9%). The int8-clip + power-of-2 stack can't support depth: hidden layers add dead-shift compounding, not capacity.

2. **Kernel size k5 is the sweet spot.** At (d4, direct): k5=88.22% > k4=86.73% > k3=86.38%. Wider receptive field captures more stroke structure — and k5 wins on *params* too (144 vs 169 spatial points).

3. **Dense width 2–9 is the band; d16 wastes params.** At (k5, direct): d2=87.68, d4=88.22, d9=86.90 — within 1.3pp across a 4.5× param range. d16 is worse than d9 at near-2× the params.

**Efficient frontier:** `k5_d2_direct` (1,232 params, 87.68%) — fewest params in the top tier.

## How the discrete math works

Each weight is a 4-bit signed code; `decode()` maps it to a power of two:

```
code (int8)  →  sign × 2^(magnitude-4)
  0          →   0            (zero-skip: no shift, no add)
  1..4       →   +2^-3 .. +1  (positive powers)
  9..12      →  -2^-3 .. -1   (negative powers)
  5,6,7      →  +2, +4, +8    (large positive)
  13,14,15   →  -2, -4, -8    (large negative)
```

A layer's pre-activation is `clip(sum(w_i · x_i) >> k, -127, +127)` — every multiply is a bit-shift, accumulation stays int8. The per-neuron gain `k` (a shift exponent) normalizes the accumulation into the int8 range, replacing a bias.

**Training** has no gradients. Two phases, both discrete:
- **Finite-difference weight probing**: gradient-vote the top-64 weights by backprop-style gradient *magnitude* (used only to prioritize which weights to probe, not to update), then try stepping each to its neighbor power-of-two; accept iff cross-entropy drops on the minibatch.
- **k-sweep** (every 50 rounds): each gain `k` probed ±1 greedily on a batch.

## Quickstart

```bash
python3 data.py     # download MNIST (~11 MB) → data/mnist.npz
python3 analyze.py  # verify champion, regenerate sweep-analysis.png
```

To reproduce the full 36-config sweep (~73 min, one CPU core):

```bash
python3 sweep.py
```

Checkpoints for the champion (`k5_d4_direct`) and the efficiency king (`k5_d2_direct`) ship in [`checkpoints/`](checkpoints/).

## Files

| file | what |
|---|---|
| `sweep.py` | `Net` class (forward/backward/train) + 36-config sweep runner |
| `analyze.py` | verify checkpoints, diagnose, regenerate `sweep-analysis.png` |
| `data.py` | torch-free MNIST loader (urllib) |
| `results.csv` | all 36 configs: params, val, time, final k's |
| `sweep-analysis.png` | heatmaps + confusion + params-vs-acc + recall |
| `checkpoints/` | champion (`best_mnist_k5d4.npz`) + efficiency king |
| `sweep.log` | full training log |

## Champion final state

```
k5_d4_direct:  val 88.22%  train 88.85%  (no overfit)  2,464 weights + 9 gains

branch sat%  gain k
b0 V-line   30%   kc0=4   (÷16, strong)
b1 H-line    5%   kc1=6   (÷64, weak)
b2 diag\     0%   kc2=7   (÷128, full range)
b3 diag/    33%   kc3=4   (÷16, strong)
dense/pre_out: 0% saturation everywhere
```

Remaining weak classes are the classic MNIST curve/loop confusions (2↔3: 81.6/85.0%, 5↔8: 83.1/84.7%) — the open target for the next architecture.

## License

MIT
