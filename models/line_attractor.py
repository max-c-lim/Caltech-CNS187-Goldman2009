"""
Line attractor network model from Goldman (2009).

The connectivity matrix is a rank-1 outer product w_ij = b_i * c_j of two
vectors b and c. The vector b is the unique right eigenvector of W with
eigenvalue b·c, which is tuned to 1 to give a neutrally stable (persistent)
memory mode. All other eigenmodes have eigenvalue 0 and decay with time
constant tau.

Supplementary: "The connectivity matrix w of this network was generated as an
outer product of two randomly generated vectors b and c so that the weights are
given by w_ij = b_i*c_j. This network has an eigenvector equal to the vector b
with an eigenvalue corresponding to the inner product b·c. This inner product
was chosen to equal 1 so as to give a persistent mode of activity. All other
eigenmodes had corresponding eigenvalues of 0."
"""

import numpy as np
from scipy.integrate import odeint


class LineAttractor:
    """
    Line attractor recurrent network (Goldman 2009).

    Weight matrix W = outer(b, c) is rank-1. The vector b is the right
    eigenvector with eigenvalue b·c = 1 (persistent mode). All other modes
    have eigenvalue 0 and decay with time constant tau.

    Network dynamics:
        tau * dr_i/dt = -r_i + sum_j w_ij * r_j + a_i * x(t)

    where a is a per-neuron input weight vector and x(t) is a scalar input
    signal read from the discrete input passed to __call__.

    Parameters
    ----------
    N : int
        Number of neurons.
    tau : float
        Time constant in milliseconds.
    dt : float
        Simulation timestep in milliseconds.
    b : array-like, optional
        Right eigenvector / persistent mode direction (N,). If None,
        drawn from Uniform[0, 1].
    c : array-like, optional
        Left eigenvector used as readout weights (N,). If None, set to
        b / (b·b) for a symmetric rank-1 matrix (W = outer(b,b) / ||b||²).
        If provided, it is rescaled so that b·c = 1.
    a : array-like, optional
        Per-neuron input weights a_i (N,). Can be set later via
        compute_input_weights() or random_pulse_input().
    rng : int, np.random.Generator, or None
        Seed or Generator for reproducibility when b or c are generated.
    max_t : float
        Maximum simulation duration in milliseconds (default 15,000).
    """

    def __init__(self, N, tau, dt, b=None, c=None, a=None, rng=None, max_t=15_000):
        self.N = N
        self.tau   = tau   / 1000.0   # ms -> s
        self.dt    = dt    / 1000.0   # ms -> s
        self.max_t = max_t / 1000.0   # ms -> s

        self.t = np.arange(0, self.max_t, self.dt)

        rng = np.random.default_rng(rng)

        if b is None:
            b = rng.uniform(0, 1, N)
        b = np.asarray(b, dtype=float)

        if c is None:
            # Symmetric rank-1: c = b / (b·b) guarantees b·c = 1
            c = b / np.dot(b, b)
        else:
            c = np.asarray(c, dtype=float)
            inner = np.dot(b, c)
            if np.isclose(inner, 0.0):
                raise ValueError("b and c are orthogonal; b·c = 0 gives no persistent mode.")
            c = c / inner  # rescale so b·c = 1

        self.b = b
        self.c = c

        # W_ij = b_i * c_j; right eigenvector b with eigenvalue b·c = 1
        self.W = np.outer(b, c)

        # Oblique projection onto span(b) along null space of c^T.
        self.P_para = np.outer(b, c)
        self.P_perp = np.eye(N) - self.P_para

        # c extracts the b-mode amplitude: c·r = α where r = α*b + r_perp
        self.readout_weights = c.copy()

        self.a = np.asarray(a, dtype=float) if a is not None else None

    # ── Core simulation ──────────────────────────────────────────────────────

    def _ode(self, r, t, W, a, x_t, dt):
        """RHS of tau*dr/dt = -r + W@r + a*x(t); x(t) via piecewise-constant lookup."""
        idx = min(int(t / dt), len(x_t) - 1)
        return (-r + W @ r + a * x_t[idx]) / self.tau

    def __call__(self, x_t, mistuning=0.0):
        """
        Simulate neuronal responses to an arbitrary input signal.

        Parameters
        ----------
        x_t : array-like
            Input signal of length T, sampled at self.dt seconds per sample.
            Use InputPatterns to generate common signal types.
        mistuning : float
            Fractional weight perturbation: W_sim = W * (1 + mistuning).
            Negative → memory decays, positive → memory grows, 0 → persists.

        Returns
        -------
        r_all : np.ndarray
            Shape (N, T). Firing rates of all neurons at each time step.
        output : np.ndarray
            Shape (T,). Persistent-mode readout c · r at each time step.
        """
        if self.a is None:
            raise ValueError(
                "Input weights a are not set. Call compute_input_weights() "
                "or random_pulse_input() before calling the network."
            )
        x_t = np.asarray(x_t, dtype=float)
        T = len(x_t)
        W_sim = self.W * (1.0 + mistuning)
        r_t = odeint(self._ode, np.zeros(self.N), self.t[:T],
                     args=(W_sim, self.a, x_t, self.dt))   # (T, N)
        r_all  = r_t.T                        # (N, T)
        output = r_t @ self.readout_weights   # (T,)
        return r_all, output

    # ── Input weight design ───────────────────────────────────────────────────

    def compute_input_weights(self, T_p_ms, target_parallel=1.0, target_perp=None):
        """
        Compute and store the per-neuron input weights a that drive the network
        to a desired state at the end of the pulse.

        Derivation
        ----------
        Parallel mode (α = c·r): tau * dα/dt = c·(a*x) = (c·a) * x.
        Starting from α(0) = 0 with constant input a_para = (tau/T_p)*target_parallel*b:
            α(T_p) = target_parallel

        Perpendicular modes (W acts as 0): tau * dr_⊥/dt = -r_⊥ + a_⊥.
        Starting from 0:
            r_⊥(T_p) = a_⊥ * (1 - exp(-T_p/tau))
            => a_⊥ = (P_perp @ target_perp) / (1 - exp(-T_p/tau))

        Parameters
        ----------
        T_p_ms : float
            Pulse duration in milliseconds.
        target_parallel : float
            Desired b-mode amplitude at end of pulse. Default 1.0.
        target_perp : array-like, optional
            Desired full state at end of pulse (only perp component used).

        Returns
        -------
        np.ndarray
            Shape (N,). Per-neuron input weights stored as self.a.
        """
        T_p = T_p_ms / 1000.0   # ms -> s
        a = (self.tau / T_p) * target_parallel * self.b

        if target_perp is not None:
            target_perp = np.asarray(target_perp, dtype=float)
            perp_proj = self.P_perp @ target_perp
            if not np.allclose(perp_proj, 0.0):
                scale = 1.0 / (1.0 - np.exp(-T_p / self.tau))
                a = a + scale * perp_proj

        self.a = a
        return a

    def random_pulse_input(self, amplitude=1.0, rng=None):
        """
        Set per-neuron input weights from Uniform[0, amplitude] and store as self.a.

        Parameters
        ----------
        amplitude : float
            Upper bound of the uniform distribution.
        rng : int, np.random.Generator, or None

        Returns
        -------
        np.ndarray
            Shape (N,).
        """
        rng = np.random.default_rng(rng)
        self.a = rng.uniform(0, amplitude, self.N)
        return self.a
