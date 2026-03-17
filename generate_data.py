"""
generate_data.py
----------------
Generate synthetic observation + hidden-state sequences from a
*true* HMM with known parameters.  Used to verify Viterbi accuracy.
"""

import numpy as np


def generate_sequence(
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    length: int,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    """
    Sample one (observation, hidden-state) sequence of the given length
    from an HMM defined by (pi, A, B).

    Parameters
    ----------
    pi     : initial-state distribution, shape (n_states,)
    A      : transition matrix,          shape (n_states, n_states)
    B      : emission matrix,            shape (n_states, n_obs)
    length : sequence length
    rng    : numpy Generator

    Returns
    -------
    obs_seq   : list[int]  — observation symbols
    state_seq : list[int]  — true hidden states
    """
    n_states = len(pi)
    states   = np.arange(n_states)
    n_obs    = B.shape[1]
    symbols  = np.arange(n_obs)

    state_seq = []
    obs_seq   = []

    # Sample initial state
    current = rng.choice(states, p=pi)
    state_seq.append(int(current))
    obs_seq.append(int(rng.choice(symbols, p=B[current])))

    # Walk the chain
    for _ in range(length - 1):
        current = rng.choice(states, p=A[current])
        state_seq.append(int(current))
        obs_seq.append(int(rng.choice(symbols, p=B[current])))

    return obs_seq, state_seq


def make_true_hmm(n_states: int, n_obs: int, seed: int = 0):
    """
    Build a random *ground-truth* HMM with well-separated emissions
    (so accuracy is meaningfully > chance).

    Returns (pi, A, B) as numpy arrays.
    """
    rng = np.random.default_rng(seed)

    # --- Initial distribution ---
    pi = rng.dirichlet(np.ones(n_states))

    # --- Transition matrix: slightly sticky (self-loops boosted) ---
    A = np.zeros((n_states, n_states))
    for i in range(n_states):
        row = rng.dirichlet(np.ones(n_states) * 0.5)
        row[i] += 1.0          # boost self-loop
        A[i] = row / row.sum()

    # --- Emission matrix: each state "prefers" its own cluster of symbols ---
    B = np.zeros((n_states, n_obs))
    chunk = max(1, n_obs // n_states)
    for i in range(n_states):
        row = rng.dirichlet(np.ones(n_obs) * 0.1)
        start = i * chunk
        end   = min(start + chunk, n_obs)
        row[start:end] += 2.0   # boost preferred symbols
        B[i] = row / row.sum()

    return pi, A, B


def generate_dataset(
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    n_sequences: int,
    seq_length: int,
    seed: int = 1,
) -> tuple[list[list[int]], list[list[int]]]:
    """
    Generate n_sequences of length seq_length from the given HMM.

    Returns
    -------
    all_obs    : list of observation sequences
    all_states : list of true hidden-state sequences
    """
    rng = np.random.default_rng(seed)
    all_obs, all_states = [], []
    for _ in range(n_sequences):
        obs, states = generate_sequence(pi, A, B, seq_length, rng)
        all_obs.append(obs)
        all_states.append(states)
    return all_obs, all_states
