# %% [markdown]
# # Figure 7: Pulse-to-Step Integration for a Line Attractor vs. a Feedforward Network
#
# Replication of Goldman (2009), Figure 7.
#
# **Core concept:** Traditional Line Attractors (feedback) are highly sensitive to weight
# mistunings—decaying rapidly if undertuned, or exploding exponentially if overtuned.
# Feedforward Integrators are much more robust because their diverse temporal basis
# functions can be linearly recombined to compensate for internal mistunings, and they
# possess an inherent "brake" when they run out of stages (or explicitly ignore late stages).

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
N      = 100
N_la   = 10    # line-attractor neuron count; change freely
T_p_ms = 100       # pulse duration (ms)
T_p    = T_p_ms / 1000  # seconds, for axis annotation only

net = FeedforwardNetwork(N=N, tau=100, dt=1)

mistunings  = [-0.06, -0.005, 0.0, 0.02]
titles      = ['Mistune weights by -6%', 'Mistune weights by -0.5%',
               'Perfectly tuned network', 'Mistune weights by +2%']
t_max_list  = [5, 5, 12, 11]

# ── Line attractor setup ──────────────────────────────────────────────────────
# b = persistent mode direction; c = b/(b·b) (symmetric rank-1, eigenvalue 1)
if N_la == 10:
    # Original paper values — preserved for exact replication.
    la_v        = np.array([0.35, 0.32, 0.28, 0.25, 0.22, 0.18, 0.15, 0.10, 0.05, 0.02])
    la_peak_raw = np.array([0.43, 0.22, 0.37, 0.29, 0.15, 0.26, 0.20, 0.08, 0.16, 0.02])
else:
    rng         = np.random.default_rng(187)
    la_v        = np.sort(rng.uniform(0.02, 0.35, size=N_la))[::-1]
    la_peak_raw = np.sort(rng.uniform(0.02, 0.43, size=N_la))[::-1]

la = LineAttractor(N=N_la, tau=100, dt=1, b=la_v)
la_peak = la.P_perp @ la_peak_raw + la_v
la.compute_input_weights(T_p_ms=T_p_ms, target_parallel=1.0, target_perp=la_peak)

# ── Feedforward base arrays ───────────────────────────────────────────────────
t_fit       = np.linspace(0, 10, 500)
G_base_fit  = net.basis_functions(t_fit)
target_step = np.ones_like(t_fit)

# ── Color palettes ────────────────────────────────────────────────────────────
colors_la = [
    '#C54A9D', '#223277', '#E32322', '#00A4E4', '#3E8E4C',
    '#555555', '#223277', '#B4B838', '#555555', '#111133',
]
colors_base = [
    '#223277', '#3E8E4C', '#E32322', '#00A4E4',
    '#C54A9D', '#B4B838', '#555555',
]

# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(15, 9))
gs_outer = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.35)

fig.text(0.5, 0.94, 'Line Attractor: Pulse-to-step integration',
         ha='center', fontsize=12)
fig.text(0.5, 0.48, 'Feedforward Integrator: Pulse-to-step integration',
         ha='center', fontsize=12)


def style_input_ax(ax, title, panel_letter, is_first_col):
    """Draw a 0.1 s boxcar pulse and style the input axis."""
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
    m     = mistunings[col]
    t_max = t_max_list[col]

    # Simulate line attractor with a boxcar pulse input
    T_col_ms = round(t_max * 1000)
    x_pulse  = InputPatterns.pulse(T_ms=T_col_ms, dt_ms=1, duration_ms=T_p_ms)
    r_all_la, out_la = la(x_pulse, mistuning=m)   # (N, T), (T,)
    t_eval = la.t[:T_col_ms]                       # seconds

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

    style_input_ax(ax_in_la, titles[col], chr(65 + col), col == 0)
    ax_in_la.set_xlim(0, t_max)

    for i in range(la.N):
        ax_neu_la.plot(t_eval, r_all_la[i],
                       color=colors_la[i % len(colors_la)], lw=1.5)

    r_peak = max(r_all_la.max(), 0.01)
    ax_neu_la.set_xlim(0, t_max)
    ax_neu_la.set_xticks([])
    ax_neu_la.set_ylim(-0.02 * r_peak, r_peak * 1.15)
    if col == 0:
        ax_neu_la.set_ylabel('Neuronal\nresponses', labelpad=2)

    ax_out_la.plot(t_eval, out_la, color='#e31a1c', lw=1.5)
    ax_out_la.plot([0, 2], [0.95, 0.95], color='k', ls=':', lw=1.5, alpha=0.7)
    ax_out_la.plot([0, 2], [1.05, 1.05], color='k', ls=':', lw=1.5, alpha=0.7)
    ax_out_la.set_xlim(0, t_max)
    ax_out_la.set_xlabel('time (sec)')

    if col == 3:
        ax_out_la.set_ylim(-0.2, 9)
        ax_out_la.set_yticks([0, 5])
        axins = ax_out_la.inset_axes([0.15, 0.4, 0.4, 0.45])
        axins.plot(t_eval, out_la, color='#e31a1c', lw=1.5)
        axins.plot([0, 2], [0.95, 0.95], 'k:', lw=1.5, alpha=0.7)
        axins.plot([0, 2], [1.05, 1.05], 'k:', lw=1.5, alpha=0.7)
        axins.set_xlim(0, 2)
        axins.set_ylim(0.5, 1.5)
        axins.set_xticks([0, 1, 2])
        axins.set_yticks([0.5, 1])
        axins.tick_params(labelsize=8)
        axins.spines['top'].set_visible(False)
        axins.spines['right'].set_visible(False)
    else:
        ax_out_la.set_ylim(-0.1, 1.4)
        ax_out_la.set_yticks([0, 0.5, 1])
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

    style_input_ax(ax_in_ff, titles[col], chr(69 + col), col == 0)
    ax_in_ff.set_xlim(0, t_max)

    # Basis function indices to plot (match paper's zoom densities)
    if col < 2:
        plot_indices = list(range(1, 50, 3))   # zoomed 5 s window
    else:
        plot_indices = list(range(0, N, 7))    # wide 12 s window
    colors_ff = [colors_base[i % len(colors_base)] for i in range(len(plot_indices))]

    # Apply mistuning: g_n -> (1+m)^n * g_n
    w_ff   = 1.0 + m
    G_fit  = G_base_fit.copy()
    for n in range(N):
        G_fit[n] *= w_ff ** n

    # Fit readout weights; panel H uses a "brake" (first 70 stages only)
    if col == 3:
        fit_mask = t_fit <= 7.0
        res = lsq_linear(G_fit[:70, fit_mask].T, target_step[fit_mask],
                         bounds=(-5.0, 5.0))
        opt_weights = np.zeros(N)
        opt_weights[:70] = res.x
    else:
        res = lsq_linear(G_fit.T, target_step, bounds=(-5.0, 5.0))
        opt_weights = res.x

    G_eval = net.basis_functions(t_eval)
    for n in range(N):
        G_eval[n] *= w_ff ** n
    out_ff = G_eval.T @ opt_weights

    for idx, p_n in enumerate(plot_indices):
        ax_neu_ff.plot(t_eval, G_eval[p_n], color=colors_ff[idx], lw=1.5)

    ax_neu_ff.set_xlim(0, t_max)
    ax_neu_ff.set_xticks([])
    if col == 2:
        ax_neu_ff.set_ylim(-0.02, 0.45)
        ax_neu_ff.set_yticks([0, 0.4])
    else:
        ax_neu_ff.set_ylim(-0.02, 0.45)
        ax_neu_ff.set_yticks([0, 0.2, 0.4])
    if col == 0:
        ax_neu_ff.set_ylabel('Neuronal\nresponses', labelpad=2)

    ax_out_ff.plot([0, 0], [0, out_ff[0]], color='#e31a1c', lw=1.5)
    ax_out_ff.plot(t_eval, out_ff, color='#e31a1c', lw=1.5)
    ax_out_ff.plot([0, 2], [0.95, 0.95], color='k', ls=':', lw=1.5, alpha=0.7)
    ax_out_ff.plot([0, 2], [1.05, 1.05], color='k', ls=':', lw=1.5, alpha=0.7)
    ax_out_ff.set_xlim(0, t_max)
    ax_out_ff.set_ylim(-0.1, 1.4)
    ax_out_ff.set_yticks([0, 0.5, 1])
    ax_out_ff.set_xlabel('time (sec)')
    if col == 0:
        ax_out_ff.set_ylabel('Summed\nOutput', labelpad=2)

fig.suptitle(
    'Figure 7: Pulse-to-Step Integration for a Line Attractor versus a Feedforward Network',
    fontsize=14, y=0.99
)

plt.savefig('figures/figure7.png', bbox_inches='tight', dpi=150)
plt.show()
print('Saved to ./figures/figure7.png')
