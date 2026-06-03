# %% [markdown]
# # Varying Input Experiment
#
# Original experiment: drive both the Line Attractor and Feedforward Network with
# four qualitatively different input waveforms to reveal how each model's dynamics
# shape the output. Panel D/H highlights low-pass filtering: the superposition of a
# slow and a fast sine wave shows the fast component attenuated in both models.

# %%
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))
sys.path.append(R'C:\Users\Rlabuser\maxlim\caltech\Caltech-CNS187-WM')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import lsq_linear

from models.feedforward import FeedforwardNetwork, basis_functions_matrix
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

# %%
# ── Parameters ────────────────────────────────────────────────────────────────
N_ff, N_la = 100, 10
tau_ms, dt_ms = 100, 1
T_ms   = 5_000          # 5-second window
dt_s   = dt_ms / 1000.0
tau_s  = tau_ms / 1000.0
t = np.arange(T_ms) * dt_s   # shape (5000,), 0 … 4.999 s

# ── Network setup (identical b, peak vectors to figure7.py) ───────────────────
net = FeedforwardNetwork(N=N_ff, tau=tau_ms, dt=dt_ms)

la_v        = np.array([0.35, 0.32, 0.28, 0.25, 0.22, 0.18, 0.15, 0.10, 0.05, 0.02])
la_peak_raw = np.array([0.43, 0.22, 0.37, 0.29, 0.15, 0.26, 0.20, 0.08, 0.16, 0.02])
la = LineAttractor(N=N_la, tau=tau_ms, dt=dt_ms, b=la_v)
la_peak = la.P_perp @ la_peak_raw + la_v
la.compute_input_weights(T_p_ms=100, target_parallel=1.0, target_perp=la_peak)

# Scale input weights so the b-mode readout reaches ~2.5 over 5 s for a DC-1 input.
# (Original weights were designed for a 100 ms pulse; for a 5 s continuous sine
# they would drive the network ~50× too hard.)
la.a = la.a * 0.05

# ── Feedforward step-fit readout weights (same as Fig 7 col C) ───────────────
t_fit      = np.linspace(0, 10, 500)
G_base_fit = basis_functions_matrix(N_ff, t_fit, tau_s)
res_ff     = lsq_linear(G_base_fit.T, np.ones_like(t_fit), bounds=(-5.0, 5.0))
w_step     = res_ff.x

# ── Input signals (all 5 s long at dt = 1 ms) ────────────────────────────────
f_slow     = 0.5    # Hz  — 2 s period, 2.5 full cycles in 5 s
f_fast     = 20.0    # Hz  — 0.2 s period; 50× faster
A_fast     = 2.0    # amplitude of fast component (large so filtering is obvious)
tau_decay  = 2.0    # s   — decay envelope for column 2

x_signals = [
    1.0 + np.sin(2 * np.pi * f_slow * t),                                      # offset sine
    np.sin(2 * np.pi * f_slow * t) * np.exp(-t / tau_decay),                   # decaying sine
    np.sin(2 * np.pi * f_slow * t),                                             # zero-mean sine
    1.0 + np.sin(2 * np.pi * f_slow * t) + A_fast * np.sin(2 * np.pi * f_fast * t),  # superposition
]
titles = [
    'Sine (offset=1, A=1)',
    'Decaying sine',
    'Sine (offset=0, A=1)',
    f'Superposition\n(slow + fast)',
]
panel_la = ['A', 'B', 'C', 'D']
panel_ff = ['E', 'F', 'G', 'H']

# ── Run all simulations upfront ───────────────────────────────────────────────
la_sims, ff_sims = [], []
for x_t in x_signals:
    r_la, out_la = la(x_t)
    la_sims.append((r_la, out_la))

    r_ff, _ = net(x_t)
    out_ff  = w_step @ r_ff
    ff_sims.append((r_ff, out_ff))

# ── Color palettes ────────────────────────────────────────────────────────────
colors_la = [
    '#C54A9D', '#223277', '#E32322', '#00A4E4', '#3E8E4C',
    '#555555', '#223277', '#B4B838', '#555555', '#111133',
]
colors_ff = ['#223277', '#3E8E4C', '#E32322', '#00A4E4', '#C54A9D', '#B4B838', '#555555']

# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 9))
gs_outer = gridspec.GridSpec(2, 4, figure=fig, hspace=0.55, wspace=0.35)

fig.text(0.5, 0.95, 'Line Attractor: Response to Varying Inputs',
         ha='center', fontsize=12)
fig.text(0.5, 0.48, 'Feedforward Integrator: Response to Varying Inputs',
         ha='center', fontsize=12)

t_max = T_ms / 1000.0   # 5 s

for col in range(4):
    x_t        = x_signals[col]
    r_la, out_la = la_sims[col]
    r_ff, out_ff = ff_sims[col]

    # y-limits for the input strip (shared between top and bottom rows)
    x_min, x_max = x_t.min(), x_t.max()
    x_margin     = max((x_max - x_min) * 0.15, 0.1)
    in_ylim      = (x_min - x_margin, x_max + x_margin)

    # ── TOP ROW: Line Attractor ───────────────────────────────────────────────
    gs_top = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_outer[0, col],
        hspace=0.25, height_ratios=[0.5, 2, 1.5]
    )
    ax_in  = fig.add_subplot(gs_top[0])
    ax_neu = fig.add_subplot(gs_top[1])
    ax_out = fig.add_subplot(gs_top[2])

    # Input strip
    ax_in.plot(t, x_t, color='red', lw=1.0)
    ax_in.axhline(0, color='red', lw=0.8, alpha=0.4)
    ax_in.set_xlim(0, t_max)
    ax_in.set_ylim(*in_ylim)
    ax_in.set_yticks([])
    ax_in.set_xticks([])
    ax_in.spines['bottom'].set_visible(False)
    ax_in.spines['left'].set_visible(False)
    ax_in.set_title(titles[col], loc='center', fontsize=10)
    ax_in.text(-0.15, 1.1, panel_la[col], transform=ax_in.transAxes,
               fontsize=12, fontweight='bold', va='bottom')
    if col == 0:
        ax_in.set_ylabel('Input', labelpad=2)

    # Neuronal responses
    for i in range(N_la):
        ax_neu.plot(t, r_la[i], color=colors_la[i], lw=1.5)
    ax_neu.set_xlim(0, t_max)
    ax_neu.set_xticks([])
    if col == 0:
        ax_neu.set_ylabel('Neuronal\nresponses', labelpad=2)

    # Summed output
    ax_out.plot(t, out_la, color='#e31a1c', lw=1.5)
    ax_out.axhline(0, color='k', lw=0.6, ls=':', alpha=0.4)
    ax_out.set_xlim(0, t_max)
    ax_out.set_xlabel('time (sec)')
    if col == 0:
        ax_out.set_ylabel('Summed\nOutput', labelpad=2)

    # ── BOTTOM ROW: Feedforward ───────────────────────────────────────────────
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=gs_outer[1, col],
        hspace=0.25, height_ratios=[0.5, 2, 1.5]
    )
    ax_in_f  = fig.add_subplot(gs_bot[0])
    ax_neu_f = fig.add_subplot(gs_bot[1])
    ax_out_f = fig.add_subplot(gs_bot[2])

    # Input strip (identical waveform)
    ax_in_f.plot(t, x_t, color='red', lw=1.0)
    ax_in_f.axhline(0, color='red', lw=0.8, alpha=0.4)
    ax_in_f.set_xlim(0, t_max)
    ax_in_f.set_ylim(*in_ylim)
    ax_in_f.set_yticks([])
    ax_in_f.set_xticks([])
    ax_in_f.spines['bottom'].set_visible(False)
    ax_in_f.spines['left'].set_visible(False)
    ax_in_f.set_title(titles[col], loc='center', fontsize=10)
    ax_in_f.text(-0.15, 1.1, panel_ff[col], transform=ax_in_f.transAxes,
                 fontsize=12, fontweight='bold', va='bottom')
    if col == 0:
        ax_in_f.set_ylabel('Input', labelpad=2)

    # Neuronal responses (subset, same indices as Fig 7 wide window)
    plot_indices = list(range(0, N_ff, 7))
    for idx, p_n in enumerate(plot_indices):
        ax_neu_f.plot(t, r_ff[p_n], color=colors_ff[idx % len(colors_ff)], lw=1.0)
    ax_neu_f.set_xlim(0, t_max)
    ax_neu_f.set_xticks([])
    if col == 0:
        ax_neu_f.set_ylabel('Neuronal\nresponses', labelpad=2)

    # Summed output
    ax_out_f.plot(t, out_ff, color='#e31a1c', lw=1.5)
    ax_out_f.axhline(0, color='k', lw=0.6, ls=':', alpha=0.4)
    ax_out_f.set_xlim(0, t_max)
    ax_out_f.set_xlabel('time (sec)')
    if col == 0:
        ax_out_f.set_ylabel('Summed\nOutput', labelpad=2)

fig.suptitle(
    'Varying Input Experiment: How Each Model Responds to Different Input Waveforms',
    fontsize=13, y=0.99
)

plt.savefig('figures/varying_input.png', bbox_inches='tight', dpi=150)
plt.show()
print('Saved figures/varying_input.png')
