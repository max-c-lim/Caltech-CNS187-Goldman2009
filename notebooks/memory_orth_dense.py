# %% [markdown]
# # Multi-Bit Memory: Orthogonal Chains vs. Line Attractor — Dense Pulses
#
# Same structure as memory_orth.py, but pulses are spaced 0.5 s apart
# (instead of 2–4 s). The simulation runs for 10 s after the last pulse,
# so the x-axis width is t_last + 10 s.
#
# TOP ROW — Orthogonal Chains: flat readout throughout [t_k, N*tau] = 10 s.
# BOTTOM ROW — Line Attractor: scalar readout = count of active bits.
#
# Figures saved:
#   figures/memory_orth_dense_2bit.png
#   figures/memory_orth_dense_7bit.png

# %%
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))
sys.path.append(R'C:\Users\Rlabuser\maxlim\caltech\Caltech-CNS187-WM')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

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
T_P_MS      = 100
T_P_S       = T_P_MS / 1000.0
N_CHAIN     = 100
PERSIST_S   = 10.0      # seconds of persistent activity after last pulse
PULSE_SEP_S = 0.5       # inter-pulse interval (seconds)
PULSE_START_S = 0.5     # time of the first pulse (leaves a short baseline)

# Networks: max_t=15 s covers all simulations in this script
_MAX_T_MS = 15_000
net = FeedforwardNetwork(N=N_CHAIN, tau=100, dt=1, max_t=_MAX_T_MS)

la_v        = np.array([0.35, 0.32, 0.28, 0.25, 0.22, 0.18, 0.15, 0.10, 0.05, 0.02])
la_peak_raw = np.array([0.43, 0.22, 0.37, 0.29, 0.15, 0.26, 0.20, 0.08, 0.16, 0.02])
la = LineAttractor(N=10, tau=100, dt=1, b=la_v, max_t=_MAX_T_MS)
la_peak = la.P_perp @ la_peak_raw + la_v
la.compute_input_weights(T_p_ms=T_P_MS, target_parallel=1.0, target_perp=la_peak)

# Pre-compute single-pulse LA response at t=0 on the full template length.
# Superposition of this template is used in _la_response to avoid odeint
# adaptive-step issues with pulses that arrive late in a long simulation.
_x_la_template = np.zeros(_MAX_T_MS)
_x_la_template[:T_P_MS] = 1.0
_r_la_single, _o_la_single = la(_x_la_template)   # (10, _MAX_T_MS), (_MAX_T_MS,)

# ── Color palettes ─────────────────────────────────────────────────────────────
_colors_la = [
    '#C54A9D', '#223277', '#E32322', '#00A4E4', '#3E8E4C',
    '#555555', '#223277', '#B4B838', '#555555', '#111133',
]
_BIT_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
    '#9467bd', '#8c564b', '#e377c2',
]


# %%
# ── Helpers ───────────────────────────────────────────────────────────────────

def _impulse(t_k_s, T_ms):
    x = np.zeros(T_ms)
    x[min(round(t_k_s * 1000), T_ms - 1)] = 1.0 / 1e-3
    return x


def _orth_simulate(bits, pulse_times_s, T_ms):
    """K independent chains; o_k is the Goldman sum ≈ b_k throughout [t_k, T]."""
    results = []
    for b_k, t_k in zip(bits, pulse_times_s):
        x_k = _impulse(t_k, T_ms) if b_k else np.zeros(T_ms)
        r_k, o_k = net(x_k)
        results.append((r_k, o_k))
    return results


def _la_response(bits, pulse_times_s, T_ms):
    """Superposition of pre-computed t=0 LA template, time-shifted per pulse."""
    r = np.zeros((la.N, T_ms))
    o = np.zeros(T_ms)
    for b, t in zip(bits, pulse_times_s):
        if b:
            i0 = min(round(t * 1000), T_ms)
            n  = T_ms - i0
            r[:, i0:] += _r_la_single[:, :n]
            o[i0:]     += _o_la_single[:n]
    return r, o


def _draw_input(ax, bits, pulse_times_s, title, letter, first_col, T_s):
    for b, t in zip(bits, pulse_times_s):
        if b:
            ax.plot([t, t, t + T_P_S, t + T_P_S], [0, 1, 1, 0], 'r-', lw=2)
    ax.axhline(0, color='red', lw=1, alpha=0.3)
    ax.set_xlim(0, T_s)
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
def plot_orth_figure(pulse_times_s, bit_patterns, col_labels,
                     bit_colors, fig_title, savepath):
    K = len(pulse_times_s)

    # Total simulation: 10 s after the last pulse ends
    t_last    = max(pulse_times_s)
    T_TOTAL_S = t_last + PERSIST_S
    T_TOTAL_MS = round(T_TOTAL_S * 1000)

    t_eval = np.arange(T_TOTAL_MS) * 1e-3   # seconds

    orth_step = max(7, N_CHAIN // 5)
    orth_idx  = list(range(0, N_CHAIN, orth_step))

    _step     = max(1, K // 3)
    la_yticks = sorted(set(range(0, K + 1, _step)) | {K})

    fig = plt.figure(figsize=(15, 9))
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.35)

    fig.text(0.5, 0.94,
             'Orthogonal Chains — K independent chains, Goldman sum (persistent flat readout)',
             ha='center', fontsize=12)
    fig.text(0.5, 0.48,
             'Line Attractor — scalar readout (output = count of active bits)',
             ha='center', fontsize=12)

    for col, (bits, label) in enumerate(zip(bit_patterns, col_labels)):
        orth       = _orth_simulate(bits, pulse_times_s, T_TOTAL_MS)
        r_la, o_la = _la_response(bits, pulse_times_s, T_TOTAL_MS)

        # ── TOP ROW: Orthogonal chains ─────────────────────────────────────────
        gst = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=gs[0, col], hspace=0.25, height_ratios=[0.5, 2, 1.5])
        a_in, a_neu, a_out = (fig.add_subplot(gst[i]) for i in range(3))

        _draw_input(a_in, bits, pulse_times_s, label, chr(65 + col), col == 0, T_TOTAL_S)

        rpk_orth = 0.01
        for k, (r_k, o_k) in enumerate(orth):
            for ni in orth_idx:
                a_neu.plot(t_eval, r_k[ni], color=bit_colors[k], lw=0.9, alpha=0.7)
            rpk_orth = max(rpk_orth, float(r_k.max()))

        a_neu.set_xlim(0, T_TOTAL_S)
        a_neu.set_xticks([])
        a_neu.set_ylim(-0.02 * rpk_orth, 1.2 * rpk_orth)
        if col == 0:
            a_neu.set_ylabel('Neuronal\nresponses', labelpad=2)

        for k, (r_k, o_k) in enumerate(orth):
            lbl = f'Bit {k + 1}' if col == 0 else None
            a_out.plot(t_eval, o_k, color=bit_colors[k], lw=1.5, label=lbl)
        a_out.axhline(0, color='k', ls=':', lw=1, alpha=0.5)
        a_out.axhline(1, color='k', ls=':', lw=1, alpha=0.5)
        a_out.set_xlim(0, T_TOTAL_S)
        a_out.set_ylim(-0.2, 1.4)
        a_out.set_yticks([0, 0.5, 1.0])
        a_out.set_xlabel('time (sec)')
        if col == 0:
            a_out.set_ylabel('Decoded\nbit value', labelpad=2)
            ncl = 2 if K >= 4 else 1
            a_out.legend(loc='upper right', fontsize=7, frameon=False, ncol=ncl)

        # ── BOTTOM ROW: Line Attractor ─────────────────────────────────────────
        gsb = gridspec.GridSpecFromSubplotSpec(
            3, 1, subplot_spec=gs[1, col], hspace=0.25, height_ratios=[0.5, 2, 1.5])
        a_in2, a_neu2, a_out2 = (fig.add_subplot(gsb[i]) for i in range(3))

        _draw_input(a_in2, bits, pulse_times_s, label, chr(69 + col), col == 0, T_TOTAL_S)

        for i in range(la.N):
            a_neu2.plot(t_eval, r_la[i], color=_colors_la[i], lw=1.5)
        rpk_la = max(float(r_la.max()), 0.01)
        a_neu2.set_xlim(0, T_TOTAL_S)
        a_neu2.set_xticks([])
        a_neu2.set_ylim(-0.02 * rpk_la, 1.15 * rpk_la)
        if col == 0:
            a_neu2.set_ylabel('Neuronal\nresponses', labelpad=2)

        a_out2.plot(t_eval, o_la, color='#e31a1c', lw=1.5)
        for cnt in range(sum(bits) + 1):
            a_out2.axhline(cnt, color='k', ls=':', lw=1, alpha=0.5)
        a_out2.set_xlim(0, T_TOTAL_S)
        a_out2.set_ylim(-0.3, K + 0.5)
        a_out2.set_yticks(la_yticks)
        a_out2.set_xlabel('time (sec)')
        if col == 0:
            a_out2.set_ylabel('Readout\n(bit count)', labelpad=2)

    fig.suptitle(fig_title, fontsize=13, y=0.99)
    plt.savefig(savepath, bbox_inches='tight', dpi=150)
    plt.show()
    plt.close(fig)
    print(f'Saved to {savepath}')


# %%
# ── 2-bit experiment ──────────────────────────────────────────────────────────
# Pulses 0.5 s apart; last pulse at 1.0 s → x-axis runs to 11 s.
pulse2    = [PULSE_START_S + k * PULSE_SEP_S for k in range(2)]   # [0.5, 1.0]
patterns2 = [(0, 0), (1, 0), (0, 1), (1, 1)]
labels2   = [
    f'00  (no pulses)',
    f'10  (pulse at {pulse2[0]} s)',
    f'01  (pulse at {pulse2[1]} s)',
    f'11  (pulses at {pulse2[0]} s and {pulse2[1]} s)',
]
print('Generating dense 2-bit figure...')
plot_orth_figure(
    pulse_times_s=pulse2,
    bit_patterns=patterns2,
    col_labels=labels2,
    bit_colors=_BIT_COLORS[:2],
    fig_title=(
        'Multi-Bit Memory: Orthogonal Chains vs. Line Attractor — 2 Bits\n'
        r'(pulses 0.5 s apart; 10 s persistent readout after last pulse)'
    ),
    savepath='figures/memory_orth_dense_2bit.png',
)

# %%
# ── 7-bit experiment ──────────────────────────────────────────────────────────
# Pulses 0.5 s apart; last pulse at 3.5 s → x-axis runs to 13.5 s.
pulse7    = [PULSE_START_S + k * PULSE_SEP_S for k in range(7)]   # [0.5..3.5]
patterns7 = [
    (0, 0, 0, 1, 0, 0, 0),
    (1, 1, 0, 0, 0, 0, 1),
    (0, 1, 1, 0, 1, 1, 0),
    (1, 1, 1, 1, 1, 1, 1),
]
labels7 = [
    '0001000  (1 bit)',
    '1100001  (3 bits)',
    '0110110  (4 bits)',
    '1111111  (7 bits)',
]
print('Generating dense 7-bit figure...')
plot_orth_figure(
    pulse_times_s=pulse7,
    bit_patterns=patterns7,
    col_labels=labels7,
    bit_colors=_BIT_COLORS,
    fig_title=(
        'Multi-Bit Memory: Orthogonal Chains vs. Line Attractor — 7 Bits\n'
        r'(pulses 0.5 s apart; 10 s persistent readout after last pulse)'
    ),
    savepath='figures/memory_orth_dense_7bit.png',
)
