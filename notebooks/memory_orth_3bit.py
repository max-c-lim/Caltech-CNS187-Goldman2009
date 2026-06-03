# %% [markdown]
# # Orthogonal Feedforward Chains: All 8 Three-Bit Patterns
#
# Shows every possible 3-bit combination (000 through 111) using K=3 independent
# orthogonal feedforward chains. Bit k is encoded by an impulse to chain k at
# time t_k. Readout = Goldman equal-weight sum → flat output throughout [t_k, N*tau].
#
# Layout: 2 rows × 4 columns (binary counting order).
#   Row 0: 000, 001, 010, 011
#   Row 1: 100, 101, 110, 111
#
# Figure saved: figures/memory_orth_3bit.png

# %%
import sys
import os
import itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))
sys.path.append(R'C:\Users\Rlabuser\maxlim\caltech\Caltech-CNS187-WM')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from models.feedforward import FeedforwardNetwork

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

# ── Parameters ────────────────────────────────────────────────────────────────
T_TOTAL_MS = 10_000
T_TOTAL_S  = T_TOTAL_MS / 1000.0
T_P_MS     = 100
T_P_S      = T_P_MS / 1000.0
N_CHAIN    = 100

t_eval = np.arange(T_TOTAL_MS) * 1e-3

net = FeedforwardNetwork(N=N_CHAIN, tau=100, dt=1, max_t=T_TOTAL_MS)

# Pulse times for 3 bits (orthogonal: no timing constraints, but spread for visual clarity)
PULSE3 = [2.0, 4.5, 7.0]   # t1, t2, t3 in seconds

BIT_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c']   # bit1=blue, bit2=orange, bit3=green
ORTH_IDX   = list(range(0, N_CHAIN, 20))          # 5 neurons per chain for display


# %%
def _impulse(t_k_s):
    x = np.zeros(T_TOTAL_MS)
    x[min(round(t_k_s * 1000), T_TOTAL_MS - 1)] = 1.0 / 1e-3
    return x


def _simulate(bits):
    """Simulate 3 orthogonal chains; returns [(r_k, o_k)] for k=0,1,2."""
    results = []
    for b_k, t_k in zip(bits, PULSE3):
        x_k = _impulse(t_k) if b_k else np.zeros(T_TOTAL_MS)
        r_k, o_k = net(x_k)
        results.append((r_k, o_k))
    return results


def _draw_input(ax, bits, title, letter, add_labels):
    for b, t in zip(bits, PULSE3):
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
    if add_labels:
        ax.set_ylabel('Input', labelpad=2)


# %%
def plot_3bit_figure():
    # All 8 patterns in binary counting order
    patterns = list(itertools.product([0, 1], repeat=3))

    fig = plt.figure(figsize=(15, 9))
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.35)

    fig.suptitle(
        'Orthogonal Feedforward Chains: All 8 Three-Bit Patterns\n'
        r'(N=100 stages/chain, $\tau$=100 ms, pulses at $t_1$=2 s, $t_2$=4.5 s, $t_3$=7 s)',
        fontsize=13, y=0.995,
    )

    for idx, bits in enumerate(patterns):
        row = idx // 4
        col = idx % 4
        add_labels = (idx == 0)   # y-axis labels only on first panel (000)

        # Build a compact column title
        bit_str = ''.join(str(b) for b in bits)
        active  = [i + 1 for i, b in enumerate(bits) if b]
        if not active:
            sub = 'no pulses'
        elif len(active) == 1:
            sub = f'bit {active[0]}'
        else:
            sub = 'bits ' + ', '.join(str(k) for k in active)
        title = f'{bit_str}  ({sub})'

        orth = _simulate(bits)

        gsc = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=gs[row, col],
            hspace=0.25, height_ratios=[0.5, 2, 1.5])
        a_in, a_neu, a_out = (fig.add_subplot(gsc[i]) for i in range(3))

        # Input
        _draw_input(a_in, bits, title, chr(65 + idx), add_labels)

        # Neurons
        rpk = 0.01
        for k, (r_k, _) in enumerate(orth):
            for ni in ORTH_IDX:
                a_neu.plot(t_eval, r_k[ni], color=BIT_COLORS[k], lw=0.9, alpha=0.7)
            rpk = max(rpk, float(r_k.max()))
        a_neu.set_xlim(0, T_TOTAL_S)
        a_neu.set_xticks([])
        a_neu.set_ylim(-0.02 * rpk, 1.2 * rpk)
        if add_labels:
            a_neu.set_ylabel('Neuronal\nresponses', labelpad=2)

        # Output
        for k, (_, o_k) in enumerate(orth):
            lbl = f'Bit {k + 1}' if add_labels else None
            a_out.plot(t_eval, o_k, color=BIT_COLORS[k], lw=1.5, label=lbl)
        a_out.axhline(0, color='k', ls=':', lw=1, alpha=0.5)
        a_out.axhline(1, color='k', ls=':', lw=1, alpha=0.5)
        a_out.set_xlim(0, T_TOTAL_S)
        a_out.set_ylim(-0.2, 1.4)
        a_out.set_yticks([0, 0.5, 1.0])
        a_out.set_xlabel('time (sec)')
        if add_labels:
            a_out.set_ylabel('Decoded\nbit value', labelpad=2)
            a_out.legend(loc='upper right', fontsize=8, frameon=False)

    plt.savefig('figures/memory_orth_3bit.png', bbox_inches='tight', dpi=150)
    plt.show()
    plt.close(fig)
    print('Saved to figures/memory_orth_3bit.png')


plot_3bit_figure()
