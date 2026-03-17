"""
generate_data.py
----------------
Defines the hand-crafted "true" HMM for the Student Energy scenario,
then generates observation + hidden-state sequences from it.

WHY hand-crafted?
-----------------
To measure Viterbi accuracy we need to know the TRUE hidden states.
In real life you never know them — that's the whole point of HMMs.
So we define a model ourselves, generate sequences from it (so we
know the true states by construction), then test Viterbi against them.

=======================================================================
SCENARIO: Student Energy Level HMM
=======================================================================

HIDDEN STATES  (things we cannot directly observe):
  0 = Low Energy
  1 = Medium Energy
  2 = High Energy

OBSERVATIONS   (things we CAN observe in class):
  0 = Sleeps in class
  1 = Distracted / on phone
  2 = Takes notes
  3 = Actively participates

-----------------------------------------------------------------------
π  — Initial state probabilities
-----------------------------------------------------------------------
  Most students start the day tired.
  P(Low)    = 0.6
  P(Medium) = 0.3
  P(High)   = 0.1

-----------------------------------------------------------------------
A  — Transition matrix   (row = current state, col = next state)
-----------------------------------------------------------------------
  Energy levels change gradually — you rarely jump from Low to High.

              → Low   Med   High
  Low      [  0.70,  0.20,  0.10  ]
  Medium   [  0.20,  0.60,  0.20  ]
  High     [  0.10,  0.30,  0.60  ]

-----------------------------------------------------------------------
B  — Emission matrix   (row = state, col = observation symbol)
-----------------------------------------------------------------------
  Each state now has a DISTINCT signature to make states separable:
    Low Energy    → mostly sleeps       (0.70)
    Medium Energy → mostly takes notes  (0.55)
    High Energy   → mostly participates (0.65)

  This reduces emission overlap so Viterbi can reliably tell states apart.

              Sleep  Dist  Notes  Part
  Low      [  0.70,  0.20,  0.07,  0.03  ]
  Medium   [  0.05,  0.20,  0.55,  0.20  ]
  High     [  0.02,  0.08,  0.25,  0.65  ]

=======================================================================
"""

import numpy as np

# -----------------------------------------------------------------------
# Hand-crafted TRUE HMM parameters
# -----------------------------------------------------------------------

TRUE_PI = np.array([0.6, 0.3, 0.1])

TRUE_A = np.array([
    [0.70, 0.20, 0.10],   # from Low    → Low, Med, High
    [0.20, 0.60, 0.20],   # from Medium → Low, Med, High
    [0.10, 0.30, 0.60],   # from High   → Low, Med, High
])

TRUE_B = np.array([
    [0.70, 0.20, 0.07, 0.03],   # Low Energy    → Sleep, Dist, Notes, Part
    [0.05, 0.20, 0.55, 0.20],   # Medium Energy → Sleep, Dist, Notes, Part
    [0.02, 0.08, 0.25, 0.65],   # High Energy   → Sleep, Dist, Notes, Part
])

# Human-readable labels (used in evaluate.py for pretty printing)
STATE_NAMES = ["Low Energy", "Medium Energy", "High Energy"]
OBS_NAMES   = ["Sleeps", "Distracted", "Takes Notes", "Participates"]

N_STATES = len(TRUE_PI)       # 3
N_OBS    = TRUE_B.shape[1]    # 4


# -----------------------------------------------------------------------
# Sequence generation
# -----------------------------------------------------------------------

def generate_sequence(
    pi:     np.ndarray,
    A:      np.ndarray,
    B:      np.ndarray,
    length: int,
    rng:    np.random.Generator,
) -> tuple[list[int], list[int]]:
    """
    Sample one (observation, hidden-state) sequence from the given HMM.

    Returns
    -------
    obs_seq   : list of integer observation indices
    state_seq : list of integer hidden state indices  (the ground truth)
    """
    n_states = len(pi)
    n_obs    = B.shape[1]

    state_seq, obs_seq = [], []

    current = int(rng.choice(n_states, p=pi))
    state_seq.append(current)
    obs_seq.append(int(rng.choice(n_obs, p=B[current])))

    for _ in range(length - 1):
        current = int(rng.choice(n_states, p=A[current]))
        state_seq.append(current)
        obs_seq.append(int(rng.choice(n_obs, p=B[current])))

    return obs_seq, state_seq


def generate_dataset(
    n_sequences: int,
    seq_length:  int,
    seed:        int = 1,
) -> tuple[list[list[int]], list[list[int]]]:
    """
    Generate n_sequences of length seq_length using the hand-crafted HMM.

    Returns
    -------
    all_obs    : list of observation sequences
    all_states : list of true hidden-state sequences
    """
    rng = np.random.default_rng(seed)
    all_obs, all_states = [], []
    for _ in range(n_sequences):
        obs, states = generate_sequence(TRUE_PI, TRUE_A, TRUE_B, seq_length, rng)
        all_obs.append(obs)
        all_states.append(states)
    return all_obs, all_states