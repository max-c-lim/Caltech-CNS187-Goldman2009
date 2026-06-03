# %% [markdown]
# # Varying Network Size Experiment
#
# Original experiment: vary the number of neurons N in both models to reveal how
# network size affects pulse-to-step integration quality.
#
# Line Attractor: more neurons provide a higher-dimensional state space for
# encoding the transient; the persistent mode is preserved for any N, so the
# output remains flat but the initial transient shape differs.
#
# Feedforward Network: more stages directly extend the integration window
# (N × τ), so small N produces a poor step approximation that decays quickly
# while large N sustains the output for much longer.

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
from models.input_patterns import InputPatterns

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

# %%
# ── Shared parameters ─────────────────────────────────────────────────────────
N_values    = [1, 10, 50, 100]
T_p_ms      = 100
tau_ms      = 100
dt_ms       = 1
tau_s       = tau_ms / 1000.0
T_p         = T_p_ms / 1000.0
t_max_list  = [5, 8, 10, 12]   # seconds per column

# Fixed fit grid for readout weight optimisation (same as figure7.py)
t_fit       = np.linspace(0, 10, 500)
target_step = np.ones_like(t_fit)

# Paper LA vectors for N=10 (preserved for exact replication)
paper_la_v        = np.array([0.35, 0.32, 0.28, 0.25, 0.22, 0.18, 0.15, 0.10, 0.05, 0.02])
paper_la_peak_raw = np.array([0.43, 0.22, 0.37, 0.29, 0.15, 0.26, 0.20, 0.08, 0.16, 0.02])

titles           = [f'N = {n}' for n in N_values]
panel_letters_top = ['A', 'B', 'C', 'D']
panel_letters_bot = ['E', 'F', 'G', 'H']

colors_base = [
    '#223277', '#3E8E4C', '#E32322', '#00A4E4',
    '#C54A9D', '#B4B838', '#555555',
]

# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(15, 9))
gs_outer = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.35)

fig.text(0.5, 0.94, 'Line Attractor: Effect of Network Size on Pulse-to-Step Integration',
         ha='center', fontsize=12)
fig.text(0.5, 0.48, 'Feedforward Integrator: Effect of Network Size on Pulse-to-Step Integration',
         ha='center', fontsize=12)


def style_input_ax(ax, title, panel_letter, is_first_col):
    ax.plot([0, 0, T_p, T_p], [0, 1, 1, 0], color='red', lw=2.0)
    ax.axhline(0, color='red', lw=1.5, xmin=0)
    ax.set_ylim(-0.1, 1.2)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_title(title, loc='center', fontsize=11)
    ax.text(-0.15, 1.2, panel_letter, transform=ax.transAxes,
            fontsize=12, fontweight='bold', va='bottom')
    if is_first_col:
        ax.set_ylabel('Input', labelpad=2)


# %%
# ── Main plotting loop ────────────────────────────────────────────────────────
for col in range(4):
    N_val    = N_values[col]
    t_max    = t_max_list[col]
    T_col_ms = round(t_max * 1000)
    x_pulse  = InputPatterns.pulse(T_ms=T_col_ms, dt_ms=1, duration_ms=T_p_ms)

    # ══════════════════════════════════════════════════════════════════════════
    # LINE ATTRACTOR
    # ══════════════════════════════════════════════════════════════════════════
    N_la = N_val
    if N_la == 10:
        la_v        = paper_la_v
        la_peak_raw = paper_la_peak_raw
    else:
        rng         = np.random.default_rng(187)
        la_v        = np.sort(rng.uniform(0.02, 0.35, size=N_la))[::-1]
        la_peak_raw = np.sort(rng.uniform(0.02, 0.43, size=N_la))[::-1]

    la = LineAttractor(N=N_la, tau=tau_ms, dt=dt_ms, b=la_v)
    la_peak = la.P_perp @ la_peak_raw + la_v
    la.compute_input_weights(T_p_ms=T_p_ms, target_parallel=1.0, target_perp=la_peak)

    r_all_la, out_la = la(x_pulse)
    t_eval = la.t[:T_col_ms]

    # ══════════════════════════════════════════════════════════════════════════
    # FEEDFORWARD NETWORK
    # ══════════════════════════════════════════════════════════════════════════
    N_ff = N_val
    net  = FeedforwardNetwork(N=N_ff, tau=tau_ms, dt=dt_ms)
    G_fit = net.basis_functions(t_fit)                         # (N_ff, 500)
    res   = lsq_linear(G_fit.T, target_step, bounds=(-5.0, 5.0))
    opt_weights = res.x                                        # (N_ff,)

    G_eval  = net.basis_functions(t_eval)                     # (N_ff, T_col)
    out_ff  = G_eval.T @ opt_weights                          # (T_col,)

    # ══════════════════════════════════════════════════════════════════════════
    # TOP ROW: LINE ATTRACTOR (panels A–D)
    # ══════════════════════════════════════════════════════════════════════════
    gs_top = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_outer[0, col],
        hspace=0.25, height_ratios=[0.5, 2, 1.5]
    )
    ax_in_la  = fig.add_subplot(gs_top[0])
    ax_neu_la = fig.add_subplot(gs_top[1])
    ax_out_la = fig.add_subplot(gs_top[2])

    style_input_ax(ax_in_la, titles[col], panel_letters_top[col], col == 0)
    ax_in_la.set_xlim(0, t_max)

    for i in range(N_la):
        ax_neu_la.plot(t_eval, r_all_la[i],
                       color=colors_base[i % len(colors_base)], lw=1.5)
    r_peak = max(r_all_la.max(), 0.01)
    ax_neu_la.set_xlim(0, t_max)
    ax_neu_la.set_xticks([])
    ax_neu_la.set_ylim(-0.02 * r_peak, r_peak * 1.15)
    if col == 0:
        ax_neu_la.set_ylabel('Neuronal\nresponses', labelpad=2)

    ax_out_la.plot(t_eval, out_la, color='#e31a1c', lw=1.5)
    ax_out_la.plot([0, t_max], [0.95, 0.95], color='k', ls=':', lw=1.5, alpha=0.7)
    ax_out_la.plot([0, t_max], [1.05, 1.05], color='k', ls=':', lw=1.5, alpha=0.7)
    ax_out_la.set_xlim(0, t_max)
    ax_out_la.set_ylim(-0.1, 1.4)
    ax_out_la.set_yticks([0, 0.5, 1])
    ax_out_la.set_xlabel('time (sec)')
    if col == 0:
        ax_out_la.set_ylabel('Summed\nOutput', labelpad=2)

    # ══════════════════════════════════════════════════════════════════════════
    # BOTTOM ROW: FEEDFORWARD INTEGRATOR (panels E–H)
    # ══════════════════════════════════════════════════════════════════════════
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_outer[1, col],
        hspace=0.25, height_ratios=[0.5, 2, 1.5]
    )
    ax_in_ff  = fig.add_subplot(gs_bot[0])
    ax_neu_ff = fig.add_subplot(gs_bot[1])
    ax_out_ff = fig.add_subplot(gs_bot[2])

    style_input_ax(ax_in_ff, titles[col], panel_letters_bot[col], col == 0)
    ax_in_ff.set_xlim(0, t_max)

    # Plot a representative subset of basis functions (up to 10)
    n_to_plot    = min(N_ff, 10)
    plot_indices = [N_ff * i // n_to_plot for i in range(n_to_plot)]
    colors_ff    = [colors_base[i % len(colors_base)] for i in range(n_to_plot)]

    for idx, p_n in enumerate(plot_indices):
        ax_neu_ff.plot(t_eval, G_eval[p_n], color=colors_ff[idx], lw=1.5)

    g_max = max(G_eval[plot_indices].max(), 0.01)
    ax_neu_ff.set_xlim(0, t_max)
    ax_neu_ff.set_xticks([])
    ax_neu_ff.set_ylim(-0.02 * g_max, g_max * 1.15)
    if col == 0:
        ax_neu_ff.set_ylabel('Neuronal\nresponses', labelpad=2)

    ax_out_ff.plot([0, 0], [0, out_ff[0]], color='#e31a1c', lw=1.5)
    ax_out_ff.plot(t_eval, out_ff, color='#e31a1c', lw=1.5)
    ax_out_ff.plot([0, t_max], [0.95, 0.95], color='k', ls=':', lw=1.5, alpha=0.7)
    ax_out_ff.plot([0, t_max], [1.05, 1.05], color='k', ls=':', lw=1.5, alpha=0.7)
    ax_out_ff.set_xlim(0, t_max)
    ax_out_ff.set_ylim(-0.1, 1.4)
    ax_out_ff.set_yticks([0, 0.5, 1])
    ax_out_ff.set_xlabel('time (sec)')
    if col == 0:
        ax_out_ff.set_ylabel('Summed\nOutput', labelpad=2)

fig.suptitle(
    'Varying Network Size: Pulse-to-Step Integration vs. Number of Neurons N',
    fontsize=14, y=0.99
)

plt.savefig('figures/varying_neurons.png', bbox_inches='tight', dpi=150)
plt.show()
print('Saved figures/varying_neurons.png')
