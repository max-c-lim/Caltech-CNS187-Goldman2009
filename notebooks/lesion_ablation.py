# %% [markdown]
# # Lesion/Ablation Experiment
#
# Original experiment: ablate neurons in both the Line Attractor and Feedforward Network,
# observe the degradation in pulse-to-step integration, then retrain readout weights
# to test how well each model recovers.
#
# Feedforward ablation rule: neuron k → response = 0; all neurons after k restart
# their basis-function index from 0 (each neuron receives raw input, so the chain
# restarts after the break).
#
# Line attractor ablation rule: zero out row k and column k of W = outer(b, c),
# fully disconnecting neuron k from the recurrent dynamics.

# %%
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))
sys.path.append(R'C:\Users\Rlabuser\maxlim\caltech\Caltech-CNS187-WM')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import lsq_linear
from scipy.integrate import odeint

from models.feedforward import FeedforwardNetwork, basis_function, basis_functions_matrix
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
# ── Helper: feedforward lesion ─────────────────────────────────────────────────
def lesion_feedforward_basis(G_orig, ablated_neurons, tau_s, t_array):
    """
    Return modified basis matrix where ablated neurons contribute nothing and
    neurons after each ablation restart their basis-function index from 0.
    """
    G_new = G_orig.copy()
    ablated = set(ablated_neurons)
    effective_n = 0
    for neuron in range(G_orig.shape[0]):
        if neuron in ablated:
            G_new[neuron] = 0.0
            effective_n = 0
        else:
            if effective_n != neuron:
                G_new[neuron] = basis_function(effective_n, t_array, tau_s)
            effective_n += 1
    return G_new


# %%
# ── Shared parameters ──────────────────────────────────────────────────────────
N_ff   = 100
N_la   = 10    # line-attractor neuron count; change freely
T_p_ms = 100      # pulse duration (ms)
T_p    = T_p_ms / 1000.0
T_col_ms = 12_000  # simulation window for all panels

net = FeedforwardNetwork(N=N_ff, tau=100, dt=1)

# Fitting grid (same as figure7.py)
t_fit       = np.linspace(0, 10, 500)
tau_s       = net.tau   # 0.1 s
G_base_fit  = basis_functions_matrix(N_ff, t_fit, tau_s)
target_step = np.ones_like(t_fit)

# ── Line attractor setup (identical to figure7.py) ────────────────────────────
if N_la == 10:
    la_v        = np.array([0.35, 0.32, 0.28, 0.25, 0.22, 0.18, 0.15, 0.10, 0.05, 0.02])
    la_peak_raw = np.array([0.43, 0.22, 0.37, 0.29, 0.15, 0.26, 0.20, 0.08, 0.16, 0.02])
else:
    rng         = np.random.default_rng(187)
    la_v        = np.sort(rng.uniform(0.02, 0.35, size=N_la))[::-1]
    la_peak_raw = np.sort(rng.uniform(0.02, 0.43, size=N_la))[::-1]

la = LineAttractor(N=N_la, tau=100, dt=1, b=la_v)
la_peak = la.P_perp @ la_peak_raw + la_v
la.compute_input_weights(T_p_ms=T_p_ms, target_parallel=1.0, target_perp=la_peak)

# Baseline: simulate with no ablation to get reference output
x_pulse_full = InputPatterns.pulse(T_ms=T_col_ms, dt_ms=1, duration_ms=T_p_ms)
t_eval = la.t[:T_col_ms]   # seconds

G_eval_base = basis_functions_matrix(N_ff, t_eval, tau_s)
res_base = lsq_linear(G_base_fit.T, target_step, bounds=(-5.0, 5.0))
w_ff_base = res_base.x

# ── Ablation scenarios (4 columns) ────────────────────────────────────────────
la_ablations = [
    [],
    [5],
    [3, 5, 7],
    [1, 3, 5, 7, 9],
]
ff_ablations = [
    [],
    [49],
    [24, 49, 74],
    [9, 19, 29, 39, 49, 59, 69, 79, 89, 99],
]
titles = [
    'No ablation',
    '1 neuron ablated',
    '3 neurons ablated',
    f'{N_la//2} neurons ablated',
]
panel_letters_top = ['A', 'B', 'C', 'D']
panel_letters_bot = ['E', 'F', 'G', 'H']

colors_la = [
    '#C54A9D', '#223277', '#E32322', '#00A4E4', '#3E8E4C',
    '#555555', '#223277', '#B4B838', '#555555', '#111133',
]
colors_base_ff = [
    '#223277', '#3E8E4C', '#E32322', '#00A4E4',
    '#C54A9D', '#B4B838', '#555555',
]

# 7 FF neurons that are never ablated in any column, spread evenly across N_ff.
# Fixed once so the same neuron gets the same color in every column.
_all_ff_ablated = set().union(*[set(abl) for abl in ff_ablations])
_ff_candidates  = [i for i in range(N_ff) if i not in _all_ff_ablated]
ff_plot_indices = [_ff_candidates[i * len(_ff_candidates) // 7] for i in range(7)]
ff_plot_colors  = colors_base_ff   # exactly 7 entries

# %%
# ── Pre-compute all ablation results ──────────────────────────────────────────
la_results = []   # list of dicts per column
ff_results = []

for col in range(4):
    # ── LINE ATTRACTOR ──
    la_abl = la_ablations[col]
    W_lesioned = la.W.copy()
    for k in la_abl:
        W_lesioned[k, :] = 0.0
        W_lesioned[:, k] = 0.0

    r_t_les = odeint(la._ode, np.zeros(N_la), t_eval,
                     args=(W_lesioned, la.a, x_pulse_full, la.dt))
    r_all_les = r_t_les.T   # (N, T)
    out_la_les = r_t_les @ la.readout_weights

    la_results.append({
        'W_lesioned': W_lesioned,
        'r_all': r_all_les,
        'out_les': out_la_les,
        'ablated': la_abl,
    })

    # ── FEEDFORWARD ──
    ff_abl = ff_ablations[col]

    G_fit_les  = lesion_feedforward_basis(G_base_fit, ff_abl, tau_s, t_fit)
    G_eval_les = lesion_feedforward_basis(G_eval_base, ff_abl, tau_s, t_eval)

    out_ff_les = G_eval_les.T @ w_ff_base

    ff_results.append({
        'G_eval_les': G_eval_les,
        'out_les': out_ff_les,
        'ablated': ff_abl,
    })

# %%
# ── Figure A: Lesion Response (2×4 grid, like Fig 7) ─────────────────────────
fig = plt.figure(figsize=(16, 9))
gs_outer = gridspec.GridSpec(2, 4, figure=fig, hspace=0.55, wspace=0.35)

fig.text(0.5, 0.95, 'Line Attractor: Neuron Ablation',
         ha='center', fontsize=12)
fig.text(0.5, 0.48, 'Feedforward Integrator: Neuron Ablation',
         ha='center', fontsize=12)


def style_input_ax(ax, title, panel_letter, is_first_col):
    ax.plot([0, 0, T_p, T_p], [0, 1, 1, 0], color='red', lw=2.0)
    ax.axhline(0, color='red', lw=1.5, xmin=0)
    ax.set_ylim(-0.1, 1.2)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_title(title, loc='center', fontsize=10)
    ax.text(-0.15, 1.2, panel_letter, transform=ax.transAxes,
            fontsize=12, fontweight='bold', va='bottom')
    if is_first_col:
        ax.set_ylabel('Input', labelpad=2)


t_max = T_col_ms / 1000.0

for col in range(4):
    la_r = la_results[col]
    ff_r = ff_results[col]

    # ── TOP ROW: Line Attractor ──
    gs_top = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_outer[0, col],
        hspace=0.25, height_ratios=[0.5, 2, 1.5]
    )
    ax_in  = fig.add_subplot(gs_top[0])
    ax_neu = fig.add_subplot(gs_top[1])
    ax_out = fig.add_subplot(gs_top[2])

    style_input_ax(ax_in, titles[col], panel_letters_top[col], col == 0)
    ax_in.set_xlim(0, t_max)

    for i in range(N_la):
        ax_neu.plot(t_eval, la_r['r_all'][i],
                    color='#aaaaaa' if i in la_r['ablated'] else colors_la[i % len(colors_la)],
                    lw=1.0 if i in la_r['ablated'] else 1.5,
                    alpha=0.4 if i in la_r['ablated'] else 1.0)
    r_peak = max(la_r['r_all'].max(), 0.01)
    ax_neu.set_xlim(0, t_max)
    ax_neu.set_xticks([])
    ax_neu.set_ylim(-0.02 * r_peak, r_peak * 1.15)
    if col == 0:
        ax_neu.set_ylabel('Neuronal\nresponses', labelpad=2)

    ax_out.plot(t_eval, la_r['out_les'], color='#e31a1c', lw=1.5)
    ax_out.axhline(1.0, color='k', ls=':', lw=1.0, alpha=0.5)
    ax_out.set_xlim(0, t_max)
    ax_out.set_xlabel('time (sec)')
    if col == 0:
        ax_out.set_ylabel('Summed\nOutput', labelpad=2)

    # ── BOTTOM ROW: Feedforward ──
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_outer[1, col],
        hspace=0.25, height_ratios=[0.5, 2, 1.5]
    )
    ax_in_f  = fig.add_subplot(gs_bot[0])
    ax_neu_f = fig.add_subplot(gs_bot[1])
    ax_out_f = fig.add_subplot(gs_bot[2])

    style_input_ax(ax_in_f, titles[col], panel_letters_bot[col], col == 0)
    ax_in_f.set_xlim(0, t_max)

    for idx, p_n in enumerate(ff_plot_indices):
        ax_neu_f.plot(t_eval, ff_r['G_eval_les'][p_n],
                      color=ff_plot_colors[idx], lw=1.0)
    ax_neu_f.set_xlim(0, t_max)
    ax_neu_f.set_xticks([])
    ax_neu_f.set_ylim(-0.02, 0.45)
    ax_neu_f.set_yticks([0, 0.4])
    if col == 0:
        ax_neu_f.set_ylabel('Neuronal\nresponses', labelpad=2)

    ax_out_f.plot(t_eval, ff_r['out_les'], color='#e31a1c', lw=1.5)
    ax_out_f.axhline(1.0, color='k', ls=':', lw=1.0, alpha=0.5)
    ax_out_f.set_xlim(0, t_max)
    ax_out_f.set_xlabel('time (sec)')
    if col == 0:
        ax_out_f.set_ylabel('Summed\nOutput', labelpad=2)

fig.suptitle(
    'Lesion/Ablation Experiment: Neuron Removal vs. Pulse-to-Step Integration',
    fontsize=13, y=0.99
)

plt.savefig('figures/lesion_ablation.png', bbox_inches='tight', dpi=150)
plt.show()
print('Saved figures/lesion_ablation.png')
