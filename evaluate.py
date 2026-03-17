"""
evaluate.py
-----------
Trains N independent HMM models on data generated from the hand-crafted
Student Energy HMM, then evaluates each model K times using Viterbi.

Reports:
  - Per-evaluation: observations, true states, predicted states, accuracy
  - Per-model:      average accuracy over K evaluations
  - Final:          overall average accuracy across all N × K evaluations

Usage
-----
    python evaluate.py

Change N_MODELS and K_EVALS in the CONFIG block below.
"""

import numpy as np
from itertools import permutations

from hmm import HMM
from generate_data import (
    generate_dataset,
    STATE_NAMES,
    OBS_NAMES,
    N_STATES,
    N_OBS,
)

# ======================================================================
#  CONFIG — change these to whatever your professor specifies
# ======================================================================
N_MODELS        = 5     # number of independent HMM models to train
K_EVALS         = 3     # number of evaluation sequences per model
TRAIN_SEQUENCES = 60    # how many sequences to train each model on
TRAIN_LENGTH    = 50    # length of each training sequence
EVAL_LENGTH     = 30    # length of each evaluation sequence
BAUM_WELCH_ITER = 100   # max EM iterations per model
# ======================================================================


# ----------------------------------------------------------------------
# Helper: map observation / state indices → readable names
# ----------------------------------------------------------------------
def obs_to_names(seq: list[int]) -> list[str]:
    return [OBS_NAMES[o] for o in seq]

def states_to_names(seq: list[int]) -> list[str]:
    return [STATE_NAMES[s] for s in seq]


# ----------------------------------------------------------------------
# Token-level accuracy
# ----------------------------------------------------------------------
def token_accuracy(pred: list[int], true: list[int]) -> float:
    """Fraction of positions where predicted state matches true state."""
    correct = sum(p == t for p, t in zip(pred, true))
    return correct / len(true)


# ----------------------------------------------------------------------
# Label-permutation alignment
# ----------------------------------------------------------------------
def align_states(pred: list[int], true: list[int], n_states: int) -> list[int]:
    """
    HMMs learn states up to a label permutation — the model might call
    'High Energy' state 0 while the true HMM calls it state 2.

    This function tries every possible relabelling and picks the one
    that maximises accuracy, so we measure fairly.
    """
    best_acc  = -1
    best_perm = list(range(n_states))

    for perm in permutations(range(n_states)):
        mapped = [perm[p] for p in pred]
        acc    = sum(m == t for m, t in zip(mapped, true)) / len(true)
        if acc > best_acc:
            best_acc  = acc
            best_perm = list(perm)

    return [best_perm[p] for p in pred]


# ----------------------------------------------------------------------
# Main experiment
# ----------------------------------------------------------------------
def run_experiment():
    print("=" * 65)
    print("  HMM Viterbi Evaluation — Student Energy Level Scenario")
    print(f"  {N_MODELS} models  ×  {K_EVALS} evaluations each")
    print("=" * 65)

    print("\nTRUE HMM (hand-crafted):")
    print("  Hidden states : Low Energy | Medium Energy | High Energy")
    print("  Observations  : Sleeps | Distracted | Takes Notes | Participates")

    all_model_accs = []   # average accuracy per model

    for model_idx in range(N_MODELS):
        print(f"\n{'─' * 65}")
        print(f"  MODEL {model_idx + 1} / {N_MODELS}")
        print(f"{'─' * 65}")

        # ------------------------------------------------------------------
        # Generate training data (unique seed per model for variety)
        # ------------------------------------------------------------------
        train_obs, _ = generate_dataset(
            n_sequences=TRAIN_SEQUENCES,
            seq_length=TRAIN_LENGTH,
            seed=model_idx * 200,
        )

        # ------------------------------------------------------------------
        # Train a fresh HMM via Baum-Welch
        # Each model starts from a different random initialisation
        # ------------------------------------------------------------------
        model = HMM(n_states=N_STATES, n_obs=N_OBS, random_seed=model_idx)
        model.fit(train_obs, n_iter=BAUM_WELCH_ITER)

        model_eval_accs = []

        for eval_idx in range(K_EVALS):
            # --------------------------------------------------------------
            # Generate one fresh evaluation sequence (known true states)
            # --------------------------------------------------------------
            eval_obs_list, eval_true_list = generate_dataset(
                n_sequences=1,
                seq_length=EVAL_LENGTH,
                seed=model_idx * 200 + eval_idx + 1,
            )
            eval_obs        = eval_obs_list[0]
            eval_true_states = eval_true_list[0]

            # --------------------------------------------------------------
            # Run Viterbi to predict hidden states
            # --------------------------------------------------------------
            pred_states = model.viterbi(eval_obs)

            # --------------------------------------------------------------
            # Align predicted labels to true labels (fix permutation issue)
            # --------------------------------------------------------------
            pred_aligned = align_states(pred_states, eval_true_states, N_STATES)

            # --------------------------------------------------------------
            # Compute accuracy
            # --------------------------------------------------------------
            acc = token_accuracy(pred_aligned, eval_true_states)
            model_eval_accs.append(acc)

            # --------------------------------------------------------------
            # Pretty print this evaluation
            # --------------------------------------------------------------
            print(f"\n  Eval {eval_idx + 1} / {K_EVALS}")
            print(f"  Observations (indices) : {eval_obs}")
            print(f"  Observations (labels)  : {obs_to_names(eval_obs)}")
            print(f"  True states  (indices) : {eval_true_states}")
            print(f"  True states  (labels)  : {states_to_names(eval_true_states)}")
            print(f"  Pred states  (indices) : {pred_aligned}")
            print(f"  Pred states  (labels)  : {states_to_names(pred_aligned)}")
            print(f"  Accuracy               : {acc:.2%}")

        avg_model_acc = np.mean(model_eval_accs)
        all_model_accs.append(avg_model_acc)
        print(f"\n  ► Model {model_idx + 1} average accuracy "
              f"over {K_EVALS} evals: {avg_model_acc:.2%}")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    overall_avg = float(np.mean(all_model_accs))

    print(f"\n{'=' * 65}")
    print(f"  RESULTS SUMMARY")
    print(f"{'=' * 65}")
    for i, acc in enumerate(all_model_accs):
        print(f"  Model {i + 1}: avg accuracy = {acc:.2%}")
    print(f"{'─' * 65}")
    print(f"  OVERALL AVERAGE ACCURACY "
          f"({N_MODELS} models × {K_EVALS} evals) : {overall_avg:.2%}")
    print(f"{'=' * 65}")

    return overall_avg


if __name__ == "__main__":
    run_experiment()