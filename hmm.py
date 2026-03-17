"""
hmm.py
------
Hidden Markov Model with:
  - Baum-Welch (EM) training  (supports multiple random restarts)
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
    random_seed: for reproducibility of random initialisation
    """

    def __init__(self, n_states: int, n_obs: int, random_seed: int = 42):
        self.n_states = n_states
        self.n_obs    = n_obs
        self._seed    = random_seed
        self._init_params(random_seed)

    def _init_params(self, seed: int):
        """Randomly initialise π, A, B from a given seed."""
        rng = np.random.default_rng(seed)

        pi      = rng.random(self.n_states)
        self.pi = pi / pi.sum()

        A      = rng.random((self.n_states, self.n_states))
        self.A = A / A.sum(axis=1, keepdims=True)

        B      = rng.random((self.n_states, self.n_obs))
        self.B = B / B.sum(axis=1, keepdims=True)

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

        log_pi = np.log(self.pi + 1e-300)
        log_A  = np.log(self.A  + 1e-300)
        log_B  = np.log(self.B  + 1e-300)

        delta = np.full((T, S), -np.inf)
        psi   = np.zeros((T, S), dtype=int)

        # Step 1: Initialisation
        delta[0] = log_pi + log_B[:, obs_seq[0]]

        # Step 2: Recursion
        for t in range(1, T):
            for j in range(S):
                scores      = delta[t - 1] + log_A[:, j]
                psi[t, j]   = np.argmax(scores)
                delta[t, j] = scores[psi[t, j]] + log_B[j, obs_seq[t]]

        # Step 3: Termination
        best_path        = [0] * T
        best_path[T - 1] = int(np.argmax(delta[T - 1]))

        # Step 4: Backtracking
        for t in range(T - 2, -1, -1):
            best_path[t] = psi[t + 1, best_path[t + 1]]

        return best_path

    # ------------------------------------------------------------------
    # Forward / Backward  (internal — used by Baum-Welch)
    # ------------------------------------------------------------------
    def _forward(self, obs_seq: list[int]) -> np.ndarray:
        T     = len(obs_seq)
        alpha = np.zeros((T, self.n_states))
        alpha[0] = self.pi * self.B[:, obs_seq[0]]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * self.B[:, obs_seq[t]]
        return alpha

    def _backward(self, obs_seq: list[int]) -> np.ndarray:
        T    = len(obs_seq)
        beta = np.zeros((T, self.n_states))
        beta[T - 1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = self.A @ (self.B[:, obs_seq[t + 1]] * beta[t + 1])
        return beta

    # ------------------------------------------------------------------
    # Single Baum-Welch run  (returns final log-likelihood)
    # ------------------------------------------------------------------
    def _baum_welch(
        self,
        sequences: list[list[int]],
        n_iter: int,
        tol: float,
    ) -> float:
        prev_ll = -np.inf
        total_ll = -np.inf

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
                ll    = alpha[T - 1].sum()
                if ll == 0:
                    continue
                total_ll += np.log(ll + 1e-300)

                gamma  = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300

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

            self.pi = pi_num / (pi_num.sum() + 1e-300)
            self.A  = A_num  / (A_den[:, None] + 1e-300)
            self.B  = B_num  / (B_den[:, None] + 1e-300)

            if abs(total_ll - prev_ll) < tol:
                break
            prev_ll = total_ll

        return total_ll

    # ------------------------------------------------------------------
    # fit() — Baum-Welch with multiple random restarts
    # ------------------------------------------------------------------
    def fit(
        self,
        sequences:  list[list[int]],
        n_iter:     int = 100,
        tol:        float = 1e-4,
        n_restarts: int = 5,
    ):
        """
        Train the HMM using Baum-Welch with multiple random restarts.

        Runs Baum-Welch n_restarts times from different random seeds,
        then keeps whichever run achieved the highest log-likelihood.
        This dramatically reduces the chance of getting stuck in a
        bad local optimum.

        Parameters
        ----------
        sequences   : list of observation sequences
        n_iter      : max EM iterations per restart
        tol         : early-stop threshold
        n_restarts  : how many independent random restarts to try
        """
        best_ll     = -np.inf
        best_pi     = self.pi.copy()
        best_A      = self.A.copy()
        best_B      = self.B.copy()

        for r in range(n_restarts):
            # Re-initialise from a different seed each restart
            self._init_params(self._seed * 100 + r)
            ll = self._baum_welch(sequences, n_iter, tol)

            if ll > best_ll:
                best_ll = ll
                best_pi = self.pi.copy()
                best_A  = self.A.copy()
                best_B  = self.B.copy()

        # Keep the best parameters found
        self.pi = best_pi
        self.A  = best_A
        self.B  = best_B

        return self