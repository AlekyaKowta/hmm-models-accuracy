"""
hmm.py
------
Hidden Markov Model with:
  - Baum-Welch (EM) training
  - Viterbi decoding

Scenario: Student Energy Level HMM
------------------------------------
Hidden States  (what we CANNOT observe directly):
  0 = Low Energy
  1 = Medium Energy
  2 = High Energy

Observations   (what we CAN observe in class):
  0 = Sleeps in class
  1 = Distracted / on phone
  2 = Takes notes
  3 = Actively participates
"""

import numpy as np


class HMM:
    """
    Hidden Markov Model.

    Parameters
    ----------
    n_states   : number of hidden states
    n_obs      : number of distinct observation symbols
    random_seed: for reproducibility of random initialization
    """

    def __init__(self, n_states: int, n_obs: int, random_seed: int = 42):
        self.n_states = n_states
        self.n_obs    = n_obs
        rng = np.random.default_rng(random_seed)

        # Random initialisation — Baum-Welch will train these
        # toward the true handcrafted values

        # π  — initial state distribution, shape (n_states,)
        pi       = rng.random(n_states)
        self.pi  = pi / pi.sum()

        # A  — transition matrix, shape (n_states × n_states)
        A       = rng.random((n_states, n_states))
        self.A  = A / A.sum(axis=1, keepdims=True)

        # B  — emission matrix, shape (n_states × n_obs)
        B       = rng.random((n_states, n_obs))
        self.B  = B / B.sum(axis=1, keepdims=True)

    # ------------------------------------------------------------------
    # Viterbi Algorithm
    # ------------------------------------------------------------------
    def viterbi(self, obs_seq: list[int]) -> list[int]:
        """
        Find the most-likely hidden state sequence for a given
        observation sequence (log-space to avoid underflow).

        Steps
        -----
        1. Initialise  delta_1(i) = log(pi_i) + log(B[i, o_1])
        2. Recurse     delta_t(j) = max_i [delta_{t-1}(i) + log(A[i,j])]
                                    + log(B[j, o_t])
                       psi_t(j)   = argmax_i [delta_{t-1}(i) + log(A[i,j])]
        3. Terminate   best_state_T = argmax_i delta_T(i)
        4. Backtrack   follow psi backwards to get full path

        Returns
        -------
        List of predicted state indices, same length as obs_seq.
        """
        T = len(obs_seq)
        S = self.n_states

        # Log-space (epsilon avoids log(0))
        log_pi = np.log(self.pi + 1e-300)
        log_A  = np.log(self.A  + 1e-300)
        log_B  = np.log(self.B  + 1e-300)

        # delta[t, i] = best log-prob of any path ending in state i at time t
        delta = np.full((T, S), -np.inf)
        # psi[t, i]   = which previous state led to that best path
        psi   = np.zeros((T, S), dtype=int)

        # --- Step 1: Initialisation ---
        delta[0] = log_pi + log_B[:, obs_seq[0]]

        # --- Step 2: Recursion ---
        for t in range(1, T):
            for j in range(S):
                scores      = delta[t - 1] + log_A[:, j]   # score from every state i → j
                psi[t, j]   = np.argmax(scores)             # best predecessor state
                delta[t, j] = scores[psi[t, j]] + log_B[j, obs_seq[t]]

        # --- Step 3: Termination ---
        best_path        = [0] * T
        best_path[T - 1] = int(np.argmax(delta[T - 1]))

        # --- Step 4: Backtracking ---
        for t in range(T - 2, -1, -1):
            best_path[t] = psi[t + 1, best_path[t + 1]]

        return best_path

    # ------------------------------------------------------------------
    # Forward Algorithm  (internal — used by Baum-Welch)
    # ------------------------------------------------------------------
    def _forward(self, obs_seq: list[int]) -> np.ndarray:
        T     = len(obs_seq)
        alpha = np.zeros((T, self.n_states))
        alpha[0] = self.pi * self.B[:, obs_seq[0]]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * self.B[:, obs_seq[t]]
        return alpha

    # ------------------------------------------------------------------
    # Backward Algorithm  (internal — used by Baum-Welch)
    # ------------------------------------------------------------------
    def _backward(self, obs_seq: list[int]) -> np.ndarray:
        T    = len(obs_seq)
        beta = np.zeros((T, self.n_states))
        beta[T - 1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = self.A @ (self.B[:, obs_seq[t + 1]] * beta[t + 1])
        return beta

    # ------------------------------------------------------------------
    # Baum-Welch (EM) Training
    # ------------------------------------------------------------------
    def fit(self, sequences: list[list[int]], n_iter: int = 100, tol: float = 1e-4):
        """
        Train the HMM on a list of observation sequences using
        the Baum-Welch Expectation-Maximization algorithm.

        Parameters
        ----------
        sequences : list of observation sequences (each a list of ints)
        n_iter    : max EM iterations
        tol       : early stop if log-likelihood improvement < tol
        """
        prev_ll = -np.inf

        for _ in range(n_iter):
            pi_num = np.zeros(self.n_states)
            A_num  = np.zeros((self.n_states, self.n_states))
            A_den  = np.zeros(self.n_states)
            B_num  = np.zeros((self.n_states, self.n_obs))
            B_den  = np.zeros(self.n_states)
            total_ll = 0.0

            for obs_seq in sequences:
                T     = len(obs_seq)
                alpha = self._forward(obs_seq)
                beta  = self._backward(obs_seq)

                ll = alpha[T - 1].sum()
                if ll == 0:
                    continue
                total_ll += np.log(ll + 1e-300)

                # gamma[t, i] = P(state=i at t | all observations, model)
                gamma  = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300

                # xi[t, i, j] = P(state=i at t AND state=j at t+1 | obs, model)
                xi = np.zeros((T - 1, self.n_states, self.n_states))
                for t in range(T - 1):
                    denom = (
                        alpha[t, :, None]
                        * self.A
                        * self.B[:, obs_seq[t + 1]]
                        * beta[t + 1]
                    ).sum() + 1e-300
                    xi[t] = (
                        alpha[t, :, None]
                        * self.A
                        * self.B[:, obs_seq[t + 1]]
                        * beta[t + 1]
                    ) / denom

                pi_num += gamma[0]
                A_num  += xi.sum(axis=0)
                A_den  += gamma[:-1].sum(axis=0)
                for k in range(self.n_obs):
                    mask = np.array(obs_seq) == k
                    B_num[:, k] += gamma[mask].sum(axis=0)
                B_den += gamma.sum(axis=0)

            # M-step: update parameters
            self.pi = pi_num / (pi_num.sum() + 1e-300)
            self.A  = A_num  / (A_den[:, None] + 1e-300)
            self.B  = B_num  / (B_den[:, None] + 1e-300)

            if abs(total_ll - prev_ll) < tol:
                break
            prev_ll = total_ll

        return self