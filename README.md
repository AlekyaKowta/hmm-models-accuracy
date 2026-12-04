# Hidden Markov Model from scratch: Baum-Welch + Viterbi

A Hidden Markov Model written from scratch in NumPy, with no HMM libraries. It learns its parameters with **Baum-Welch (EM)** and decodes hidden states with the **Viterbi algorithm**. It is tested on data where the true hidden states are known, so its accuracy can be measured directly.

## The scenario: student energy levels

| | |
|---|---|
| **Hidden states** | Low, Medium, High energy |
| **Observations** | Sleeps in class, Distracted, Takes notes, Actively participates |

A hand-built "true" HMM (`generate_data.py`) generates observation sequences, so the real hidden states are known. The learned model never sees those states. It sees only the observations, then has to recover the states with Viterbi.

## How it works

- **`hmm.py`** has the `HMM` class:
  - Baum-Welch training with forward-backward passes, run from several random starts; the run with the highest log-likelihood is kept.
  - Viterbi decoding in log space, so long sequences don't underflow.
- **`generate_data.py`** defines the true π, A and B, and samples (observation, state) sequences from them.
- **`evaluate.py`** trains N independent models and runs K evaluations on each.
  - An HMM learns its states in no fixed order. The script tries every way of matching learned states to true states and keeps the best match before scoring accuracy.

## Results

With the default settings (5 models × 3 evaluations, 5 restarts each, 60 training sequences of length 50):

| Model | 1 | 2 | 3 | 4 | 5 | **Overall** |
|---|---|---|---|---|---|---|
| State accuracy | 66.7% | 71.1% | 70.0% | 73.3% | 83.3% | **72.9%** |

Guessing at random would be about 33% with three states.

## Run it

```bash
pip install numpy
python evaluate.py
```

Change the `CONFIG` block at the top of `evaluate.py` to set the number of models, evaluations, sequence lengths, EM iterations and restarts.
