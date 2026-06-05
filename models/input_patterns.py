"""
Factory methods for common input signal patterns.

All methods return a 1-D numpy array sampled at dt_ms resolution. The array
can be passed directly to FeedforwardNetwork.__call__ to simulate the network
response.
"""

import numpy as np


class InputPatterns:
    """Static factory methods for generating discrete input signals."""

    @staticmethod
    def impulse(T_ms, dt_ms, amplitude=1.0):
        """
        Dirac delta approximation at t=0.

        The spike height is scaled by 1/dt so that when convolved with a
        basis function kernel and multiplied by dt, the result recovers the
        continuous impulse response g_n(t) when amplitude=1.

        Parameters
        ----------
        T_ms : float
            Total signal duration in milliseconds.
        dt_ms : float
            Sampling interval in milliseconds.
        amplitude : float
            Integrated impulse area (default 1.0 gives unit impulse response).

        Returns
        -------
        np.ndarray
            Signal of length round(T_ms / dt_ms).
        """
        n = round(T_ms / dt_ms)
        x = np.zeros(n)
        x[0] = amplitude / (dt_ms / 1000.0)
        return x

    @staticmethod
    def step(T_ms, dt_ms, amplitude=1.0, onset_ms=0.0):
        """
        Constant-amplitude step starting at onset_ms.

        Parameters
        ----------
        T_ms : float
            Total signal duration in milliseconds.
        dt_ms : float
            Sampling interval in milliseconds.
        amplitude : float
            Step height.
        onset_ms : float
            Time of step onset in milliseconds (default 0).

        Returns
        -------
        np.ndarray
            Signal of length round(T_ms / dt_ms).
        """
        n = round(T_ms / dt_ms)
        x = np.zeros(n)
        onset_idx = round(onset_ms / dt_ms)
        x[onset_idx:] = amplitude
        return x

    @staticmethod
    def pulse(T_ms, dt_ms, duration_ms, amplitude=1.0, onset_ms=0.0):
        """
        Rectangular pulse of given duration.

        Parameters
        ----------
        T_ms : float
            Total signal duration in milliseconds.
        dt_ms : float
            Sampling interval in milliseconds.
        duration_ms : float
            Pulse width in milliseconds.
        amplitude : float
            Pulse height (default 1.0).
        onset_ms : float
            Pulse onset time in milliseconds (default 0).

        Returns
        -------
        np.ndarray
            Signal of length round(T_ms / dt_ms).
        """
        n = round(T_ms / dt_ms)
        x = np.zeros(n)
        onset_idx = round(onset_ms / dt_ms)
        end_idx = round((onset_ms + duration_ms) / dt_ms)
        x[onset_idx:end_idx] = amplitude
        return x

    @staticmethod
    def ramp(T_ms, dt_ms, slope, onset_ms=0.0):
        """
        Linearly increasing signal from onset_ms.

        Parameters
        ----------
        T_ms : float
            Total signal duration in milliseconds.
        dt_ms : float
            Sampling interval in milliseconds.
        slope : float
            Ramp slope in amplitude per second.
        onset_ms : float
            Ramp start time in milliseconds (default 0).

        Returns
        -------
        np.ndarray
            Signal of length round(T_ms / dt_ms).
        """
        n = round(T_ms / dt_ms)
        x = np.zeros(n)
        onset_idx = round(onset_ms / dt_ms)
        dt_s = dt_ms / 1000.0
        t_ramp = np.arange(n - onset_idx) * dt_s
        x[onset_idx:] = slope * t_ramp
        return x
