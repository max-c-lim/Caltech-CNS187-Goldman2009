"""
Feedforward network model from Goldman (2009).

A chain of N linear low-pass filters with time constant tau performs temporal
integration by decomposing its output into a set of basis functions g_n(t).
"""

import numpy as np
from math import factorial
from scipy.optimize import lsq_linear


def basis_function(n, t, tau):
    """
    Compute the n-th temporal basis function g_n(t).

    g_n(t) = (1/n!) * (t/tau)^n * exp(-t/tau)

    Parameters
    ----------
    n : int
        Stage index (0-indexed).
    t : array-like
        Time points in seconds.
    tau : float
        Time constant in seconds.

    Returns
    -------
    np.ndarray
        Basis function values at each time point.
    """
    t = np.asarray(t, dtype=float)
    t_hat = t / tau
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(t >= 0, t_hat**n / factorial(n) * np.exp(-t_hat), 0.0)
    return result


def basis_functions_matrix(N, t, tau):
    """
    Compute all N basis functions on a time array.

    Uses an incremental recurrence G[n] = G[n-1] * (t/tau) / n to avoid
    overflow from large powers.

    Parameters
    ----------
    N : int
        Number of stages (basis functions g_0 through g_{N-1}).
    t : array-like
        Time points in seconds.
    tau : float
        Time constant in seconds.

    Returns
    -------
    np.ndarray
        Shape (N, len(t)). Row n contains g_n(t).
    """
    t = np.asarray(t, dtype=float)
    t_hat = t / tau
    exp_neg = np.exp(-t_hat)

    G = np.zeros((N, len(t)))
    G[0] = exp_neg
    for n in range(1, N):
        G[n] = G[n - 1] * t_hat / n

    return G


class FeedforwardNetwork:
    """
    Feedforward chain of N linear low-pass filters (Goldman 2009, Fig. 1).

    Each stage filters its input with time constant tau. The network output is
    a weighted sum of per-stage responses. Simulates arbitrary inputs via
    discrete convolution with the stored basis-function kernels.

    Parameters
    ----------
    N : int
        Number of stages.
    tau : float
        Time constant per stage in milliseconds.
    dt : float
        Simulation timestep in milliseconds.
    weights : array-like, optional
        Readout weights of shape (N,). Defaults to ones.
    """

    def __init__(self, N, tau, dt, weights=None, max_t=15_000):
        self.N = N
        self.tau = tau / 1000.0   # ms -> s
        self.dt = dt / 1000.0    # ms -> s
        self.max_t = max_t / 1000.0  # ms -> s

        # Kernel time array
        self.t = np.arange(0, self.max_t, self.dt)

        # Pre-compute impulse-response kernels for all N neurons
        self.G = basis_functions_matrix(N, self.t, self.tau)  # (N, T_kernel)

        if weights is None:
            self.weights = np.ones(N)
        else:
            self.weights = np.asarray(weights, dtype=float)

    def __call__(self, x_t):
        """
        Simulate the network response to an arbitrary input signal.

        Each neuron's response is the causal convolution of x_t with its
        stored impulse-response kernel g_n.  The output is the weighted sum
        across neurons.

        Parameters
        ----------
        x_t : array-like
            Input signal of length T, sampled at self.dt seconds per sample.
            Use InputPatterns to generate common signal types.

        Returns
        -------
        r_all : np.ndarray
            Shape (N, T). Firing rate of each neuron at each time step.
        output : np.ndarray
            Shape (T,). Weighted readout: self.weights @ r_all.
        """
        x_t = np.asarray(x_t, dtype=float)
        T = len(x_t)
        T_k = self.G.shape[1]

        # Pad to the next power of 2 for fast FFT.
        n_fft = 1 << (T + T_k - 2).bit_length()

        # FFT of input computed once; FFT of all kernels vectorized over N.
        X_f = np.fft.rfft(x_t, n=n_fft)
        G_f = np.fft.rfft(self.G, n=n_fft, axis=1)   # (N, n_fft//2+1)

        r_all = np.fft.irfft(G_f * X_f, n=n_fft, axis=1)[:, :T] * self.dt

        return r_all, self.weights @ r_all

        # ── Baseline implementation (loop-based, kept for reference) ──────────
        # x_t = np.asarray(x_t, dtype=float)
        # T = len(x_t)
        # r_all = np.array([
        #     np.convolve(x_t, self.G[n], mode='full')[:T] * self.dt
        #     for n in range(self.N)
        # ])
        # return r_all, self.weights @ r_all

    def basis_functions(self, t, n_indices=None):
        """
        Evaluate basis functions g_n(t) analytically at given time points.

        Parameters
        ----------
        t : array-like
            Time points in seconds.
        n_indices : array-like, optional
            Which stages to compute. Defaults to all N stages.

        Returns
        -------
        np.ndarray
            Shape (len(n_indices), len(t)).
        """
        t = np.asarray(t, dtype=float)
        if n_indices is None:
            return basis_functions_matrix(self.N, t, self.tau)

        n_indices = list(n_indices)
        t_hat = t / self.tau
        exp_neg = np.exp(-t_hat)
        G = np.zeros((len(n_indices), len(t)))
        for i, n in enumerate(n_indices):
            G[i] = t_hat**n / factorial(n) * exp_neg
        return G

    def fit_weights(self, x_t, target, weight_limit=5.0):
        """
        Fit readout weights so that the network output matches a target signal.

        Simulates the network with x_t, then solves:
            min ||r_all.T @ W - target||^2  s.t.  |W_n| <= weight_limit

        Parameters
        ----------
        x_t : array-like
            Input signal of length T, sampled at self.dt.
            Use InputPatterns to generate common signal types.
        target : array-like
            Desired output of length T.
        weight_limit : float
            Maximum absolute value of any weight (default 5.0, per paper).

        Returns
        -------
        np.ndarray
            Optimal weights of shape (N,), also stored as self.weights.
        """
        x_t = np.asarray(x_t, dtype=float)
        target = np.asarray(target, dtype=float)
        r_all, _ = self(x_t)                  # (N, T)
        result = lsq_linear(r_all.T, target, bounds=(-weight_limit, weight_limit))
        self.weights = result.x
        return result.x
