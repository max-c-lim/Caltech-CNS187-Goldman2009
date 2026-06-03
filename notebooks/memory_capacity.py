# %% [markdown]
# # Memory Capacity: Multi-Bit Storage via Temporal Pulse Separation
#
# Evaluates memory capacity by showing that the feedforward (FF) network can
# store K independent bits using temporal pulse separation and K independent
# linear readout vectors, while a single line attractor (LA) can only encode
# the *count* of active bits — losing all information about *which* bits are set.
#
# Two figures are generated:
#   figures/memory_2bit.png  — primary figure (4 patterns: 00, 01, 10, 11)
#   figures/memory_7bit.png  — sidenote figure (4 representative 7-bit patterns)

# %%
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))
sys.path.append(R'C:\Users\Rlabuser\maxlim\caltech\Caltech-CNS187-WM')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import lsq_linear

from models.feedforward import FeedforwardNetwork
from models.line_attractor import LineAttractor

plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'lines.linewidth': 1.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# ── Shared parameters ─────────────────────────────────────────────────────────
T_TOTAL_MS = 10_000 # 15_000
T_TOTAL_S  = T_TOTAL_MS / 1000 
T_P_MS     = 100
T_P_S      = T_P_MS / 1000.0

# ── Networks ──────────────────────────────────────────────────────────────────
net = FeedforwardNetwork(N=100, tau=100, dt=1, max_t=T_TOTAL_MS)

la_v        = np.array([0.35, 0.32, 0.28, 0.25, 0.22, 0.18, 0.15, 0.10, 0.05, 0.02])
la_peak_raw = np.array([0.43, 0.22, 0.37, 0.29, 0.15, 0.26, 0.20, 0.08, 0.16, 0.02])
la = LineAttractor(N=10, tau=100, dt=1, b=la_v, max_t=T_TOTAL_MS)
la_peak = la.P_perp @ la_peak_raw + la_v
la.compute_input_weights(T_p_ms=T_P_MS, target_parallel=1.0, target_perp=la_peak)

# Pre-compute single-pulse LA response (pulse at t=0); used by _la_response
_x_la_pulse = np.zeros(T_TOTAL_MS)
_x_la_pulse[:T_P_MS] = 1.0
_r_la_single, _o_la_single = la(_x_la_pulse)    # (N_LA, T), (T,)

# ── Color palettes ─────────────────────────────────────────────────────────────
_colors_la = [
    '#C54A9D', '#223277', '#E32322', '#00A4E4', '#3E8E4C',
    '#555555', '#223277', '#B4B838', '#555555', '#111133',
]
_colors_ff_neuron = [
    '#223277', '#3E8E4C', '#E32322', '#00A4E4',
    '#C54A9D', '#B4B838', '#555555',
]
_BIT_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
    '#9467bd', '#8c564b', '#e377c2',
]


# %%
# ── Helpers ───────────────────────────────────────────────────────────────────

def fit_readout_weights(pulse_times_s, n_per=250, bound=5.0):
    """
    Fit K independent readout weight vectors for the FF network.

    For each bit j, finds w^(j) in R^N that satisfies:
      w^(j)^T g(t - t_j) ≈ 1  for t sampled from [t_j, T]
      w^(j)^T g(t - t_k) ≈ 0  for t sampled from [t_k, T], all k != j

    Returns W of shape (N, K); column j is the readout for bit j.
    """
    K = len(pulse_times_s)
    W = np.zeros((net.N, K))
    for j in range(K):
        rows, tgts = [], []
        for k, t_k in enumerate(pulse_times_s):
            t_samp = np.linspace(t_k + 0.05, T_TOTAL_S, n_per)
            G = net.basis_functions(t_samp - t_k)   # (N, n_per)
            rows.append(G.T)                          # (n_per, N)
            tgts.append(np.ones(n_per) if k == j else np.zeros(n_per))
        A = np.vstack(rows)
        b = np.concatenate(tgts)
        W[:, j] = lsq_linear(A, b, bounds=(-bound, bound)).x
    return W


def _ff_input(bits, pulse_times_s):
    """Sum of unit impulses at each active bit's designated time."""
    n, dt_s = T_TOTAL_MS, 1e-3
    x = np.zeros(n)
    for b, t in zip(bits, pulse_times_s):
        if b:
            x[min(round(t * 1000), n - 1)] += 1.0 / dt_s
    return x


def _la_response(bits, pulse_times_s):
    """
    LA response via superposition of a pre-computed single-pulse template.

    odeint uses an adaptive step size that can skip short pulses arriving late
    in the simulation (e.g. at t=6 s). Superposition of the t=0 response is
    exact for this linear system and avoids that issue.
    """
    r = np.zeros_like(_r_la_single)
    o = np.zeros(T_TOTAL_MS)
    for b, t in zip(bits, pulse_times_s):
        if b:
            i0 = min(round(t * 1000), T_TOTAL_MS)
            n  = T_TOTAL_MS - i0
            r[:, i0:] += _r_la_single[:, :n]
            o[i0:]     += _o_la_single[:n]
    return r, o


def _draw_input(ax, bits, pulse_times_s, title, letter, first_col):
    for b, t in zip(bits, pulse_times_s):
        if b:
            ax.plot([t, t, t + T_P_S, t + T_P_S], [0, 1, 1, 0], 'r-', lw=2)
    ax.axhline(0, color='red', lw=1, alpha=0.3)
    ax.set_xlim(0, T_TOTAL_S)
    ax.set_ylim(-0.1, 1.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_title(title, fontsize=10)
    ax.text(-0.15, 1.2, letter, transform=ax.transAxes,
            fontsize=12, fontweight='bold', va='bottom')
    if first_col:
        ax.set_ylabel('Input', labelpad=2)


# %%
def plot_memory_figure(pulse_times_s, bit_patterns, col_labels,
                       W_read, bit_colors, fig_title, savepath):
    K       = len(pulse_times_s)
    t_eval  = la.t[:T_TOTAL_MS]
    ff_idx  = list(range(0, net.N, 7))
    ff_clrs = [_colors_ff_neuron[i % len(_colors_ff_neuron)] for i in range(len(ff_idx))]
    _step       = max(1, K // 3)
    la_yticks   = sorted(set(range(0, K + 1, _step)) | {K})

    fig = plt.figure(figsize=(15, 9))
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.35)

    fig.text(0.5, 0.94,
             'Line Attractor — scalar readout (output = count of active bits)',
             ha='center', fontsize=12)
    fig.text(0.5, 0.48,
             'Feedforward Network — independent readout (each bit decoded separately)',
             ha='center', fontsize=12)

    for col, (bits, label) in enumerate(zip(bit_patterns, col_labels)):
        r_ff, _    = net(_ff_input(bits, pulse_times_s))
        r_la, o_la = _la_response(bits, pulse_times_s)
        decoded    = W_read.T @ r_ff    # (K, T)

        # ── Line Attractor (top row) ──────────────────────────────────────────
        gst = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=gs[0, col], hspace=0.25, height_ratios=[0.5, 2, 1.5])
        a_in, a_neu, a_out = (fig.add_subplot(gst[i]) for i in range(3))

        _draw_input(a_in, bits, pulse_times_s, label, chr(65 + col), col == 0)

        for i in range(la.N):
            a_neu.plot(t_eval, r_la[i], color=_colors_la[i], lw=1.5)
        rpk = max(float(r_la.max()), 0.01)
        a_neu.set_xlim(0, T_TOTAL_S)
        a_neu.set_xticks([])
        a_neu.set_ylim(-0.02 * rpk, 1.15 * rpk)
        if col == 0:
            a_neu.set_ylabel('Neuronal\nresponses', labelpad=2)

        a_out.plot(t_eval, o_la, color='#e31a1c', lw=1.5)
        for cnt in range(sum(bits) + 1):
            a_out.axhline(cnt, color='k', ls=':', lw=1, alpha=0.5)
        a_out.set_xlim(0, T_TOTAL_S)
        a_out.set_ylim(-0.3, K + 0.5)
        a_out.set_yticks(la_yticks)
        a_out.set_xlabel('time (sec)')
        if col == 0:
            a_out.set_ylabel('Readout\n(bit count)', labelpad=2)

        # ── Feedforward (bottom row) ──────────────────────────────────────────
        gsb = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=gs[1, col], hspace=0.25, height_ratios=[0.5, 2, 1.5])
        a_in2, a_neu2, a_out2 = (fig.add_subplot(gsb[i]) for i in range(3))

        _draw_input(a_in2, bits, pulse_times_s, label, chr(69 + col), col == 0)

        for ii, ni in enumerate(ff_idx):
            a_neu2.plot(t_eval, r_ff[ni], color=ff_clrs[ii], lw=1.0, alpha=0.8)
        rpk2 = max(float(r_ff[np.array(ff_idx)].max()), 0.01)
        a_neu2.set_xlim(0, T_TOTAL_S)
        a_neu2.set_xticks([])
        a_neu2.set_ylim(-0.02 * rpk2, 1.2 * rpk2)
        if col == 0:
            a_neu2.set_ylabel('Neuronal\nresponses', labelpad=2)

        for j in range(K):
            lbl = f'Bit {j + 1}' if col == 0 else None
            a_out2.plot(t_eval, decoded[j], color=bit_colors[j], lw=1.5, label=lbl)
        a_out2.axhline(0, color='k', ls=':', lw=1, alpha=0.5)
        a_out2.axhline(1, color='k', ls=':', lw=1, alpha=0.5)
        a_out2.set_xlim(0, T_TOTAL_S)
        a_out2.set_ylim(-0.2, 1.4)
        a_out2.set_yticks([0, 0.5, 1.0])
        a_out2.set_xlabel('time (sec)')
        if col == 0:
            a_out2.set_ylabel('Decoded\nbit value', labelpad=2)
            ncl = 2 if K >= 4 else 1
            a_out2.legend(loc='upper right', fontsize=7, frameon=False, ncol=ncl)

    fig.suptitle(fig_title, fontsize=13, y=0.99)
    plt.savefig(savepath, bbox_inches='tight', dpi=150)
    plt.show()
    plt.close(fig)
    print(f'Saved to {savepath}')


# %%
# ── 2-bit experiment ──────────────────────────────────────────────────────────
print('Fitting 2-bit readout weights...')
pulse2    = [0, 2]
patterns2 = [(0, 0), (1, 0), (0, 1), (1, 1)]
labels2   = [
    f'00  (no pulses)',
    f'10  (pulse at {pulse2[0]} s)',
    f'01  (pulse at {pulse2[1]} s)',
    f'11  (pulses at {pulse2[0]} s and {pulse2[1]} s)',
]
W2 = fit_readout_weights(pulse2)
print('Done. Generating 2-bit figure...')

plot_memory_figure(
    pulse_times_s=pulse2,
    bit_patterns=patterns2,
    col_labels=labels2,
    W_read=W2,
    bit_colors=_BIT_COLORS[:2],
    fig_title='Memory Capacity: 2-Bit Storage — Feedforward vs. Line Attractor',
    savepath='figures/memory_2bit.png',
)

# %%
# # ── 7-bit experiment ──────────────────────────────────────────────────────────
# print('Fitting 7-bit readout weights...')
# pulse7    = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
# patterns7 = [
#     (0, 0, 0, 1, 0, 0, 0),   # 0001000 — 1 active bit
#     (1, 1, 0, 0, 0, 0, 1),   # 1100001 — 3 active bits
#     (0, 1, 1, 0, 1, 1, 0),   # 0110110 — 4 active bits
#     (1, 1, 1, 1, 1, 1, 1),   # 1111111 — 7 active bits
# ]
# labels7 = [
#     '0001000  (1 bit)',
#     '1100001  (3 bits)',
#     '0110110  (4 bits)',
#     '1111111  (7 bits)',
# ]
# W7 = fit_readout_weights(pulse7, n_per=300)
# print('Done. Generating 7-bit figure...')

# plot_memory_figure(
#     pulse_times_s=pulse7,
#     bit_patterns=patterns7,
#     col_labels=labels7,
#     W_read=W7,
#     bit_colors=_BIT_COLORS,
#     fig_title='Memory Capacity: 7-Bit Storage — Feedforward vs. Line Attractor',
#     savepath='figures/memory_7bit.png',
# )
