"""
evaluate.py
-----------
Trains n HMM models, evaluates each k times, reports per-model
accuracy, predicted state sequences, and the final average accuracy.

Usage
-----
    python evaluate.py

Adjust the CONFIG block at the top to change the experiment settings.
"""

import numpy as np
from hmm import HMM
from generate_data import make_true_hmm, generate_dataset


# ======================================================================
#  CONFIG  — tweak these freely
# ======================================================================
N_MODELS     = 5      # number of HMM models to train
K_EVALS      = 3      # number of evaluation sequences per model
N_STATES     = 3      # hidden states (same for true HMM and learned HMMs)
N_OBS        = 6      # distinct observation symbols
TRAIN_SEQS   = 50     # training sequences per model
TRAIN_LEN    = 40     # length of each training sequence
EVAL_LEN     = 30     # length of each evaluation sequence
BAUM_WELCH_ITER = 80  # max EM iterations
# ======================================================================


def token_accuracy(pred: list[int], true: list[int]) -> float:
    """Fraction of time steps where predicted state == true state."""
    correct = sum(p == t for p, t in zip(pred, true))
    return correct / len(true)


def align_states(pred: list[int], true: list[int], n_states: int) -> list[int]:
    """
    HMMs learn states up to a *label permutation*.
    This greedy alignment maps each predicted label to its best-matching
    true label so accuracy is fairly measured.
    """
    from itertools import permutations

    # Build confusion counts
    best_acc  = -1
    best_perm = list(range(n_states))

    for perm in permutations(range(n_states)):
        mapped  = [perm[p] for p in pred]
        acc     = sum(m == t for m, t in zip(mapped, true)) / len(true)
        if acc > best_acc:
            best_acc  = acc
            best_perm = list(perm)

    return [best_perm[p] for p in pred]


def run_experiment():
    print("=" * 60)
    print(f"  HMM Viterbi Evaluation")
    print(f"  {N_MODELS} models  ×  {K_EVALS} evaluations each")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Build the single ground-truth HMM that generates all data
    # ------------------------------------------------------------------
    true_pi, true_A, true_B = make_true_hmm(N_STATES, N_OBS, seed=99)

    all_model_accs = []   # one entry per model (average over k evals)

    for model_idx in range(N_MODELS):
        print(f"\n{'─'*55}")
        print(f"  MODEL {model_idx + 1}/{N_MODELS}")
        print(f"{'─'*55}")

        # --------------------------------------------------------------
        # Generate training data for this model (different seed per model)
        # --------------------------------------------------------------
        train_obs, _ = generate_dataset(
            true_pi, true_A, true_B,
            n_sequences=TRAIN_SEQS,
            seq_length=TRAIN_LEN,
            seed=model_idx * 100,
        )

        # --------------------------------------------------------------
        # Train a fresh HMM via Baum-Welch
        # --------------------------------------------------------------
        model = HMM(n_states=N_STATES, n_obs=N_OBS, random_seed=model_idx)
        model.fit(train_obs, n_iter=BAUM_WELCH_ITER)

        model_eval_accs = []   # one entry per eval run

        for eval_idx in range(K_EVALS):
            # ----------------------------------------------------------
            # Generate one evaluation sequence
            # ----------------------------------------------------------
            eval_obs_list, eval_true_states_list = generate_dataset(
                true_pi, true_A, true_B,
                n_sequences=1,
                seq_length=EVAL_LEN,
                seed=model_idx * 100 + eval_idx + 1,
            )
            eval_obs         = eval_obs_list[0]
            eval_true_states = eval_true_states_list[0]

            # ----------------------------------------------------------
            # Viterbi decoding
            # ----------------------------------------------------------
            pred_states = model.viterbi(eval_obs)

            # ----------------------------------------------------------
            # Align labels (solve label-permutation problem)
            # ----------------------------------------------------------
            pred_aligned = align_states(pred_states, eval_true_states, N_STATES)

            # ----------------------------------------------------------
            # Accuracy
            # ----------------------------------------------------------
            acc = token_accuracy(pred_aligned, eval_true_states)
            model_eval_accs.append(acc)

            print(f"\n  Eval {eval_idx + 1}/{K_EVALS}")
            print(f"    Observations  : {eval_obs}")
            print(f"    True states   : {eval_true_states}")
            print(f"    Pred states   : {pred_aligned}")
            print(f"    Accuracy      : {acc:.2%}")

        avg_model_acc = np.mean(model_eval_accs)
        all_model_accs.append(avg_model_acc)
        print(f"\n  ► Model {model_idx + 1} average accuracy over {K_EVALS} evals: "
              f"{avg_model_acc:.2%}")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    overall_avg = np.mean(all_model_accs)
    print(f"\n{'='*60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'='*60}")
    for i, acc in enumerate(all_model_accs):
        print(f"  Model {i + 1}: avg accuracy = {acc:.2%}")
    print(f"{'─'*60}")
    print(f"  OVERALL AVERAGE ACCURACY ({N_MODELS} models × {K_EVALS} evals): "
          f"{overall_avg:.2%}")
    print(f"{'='*60}")
    return overall_avg


if __name__ == "__main__":
    run_experiment()
