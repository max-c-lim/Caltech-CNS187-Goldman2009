# %% [markdown]
# # Figure 1 B–E: Integration by a Feedforward Network
#
# Replication of Goldman (2009), Figure 1 panels B–E.
#
# **Core mechanism:** A chain of $N$ linear low-pass filters, each with time constant $\tau$, decomposes its input into a set of temporal basis functions
# $$g_n(t) = \frac{1}{n!}\left(\frac{t}{\tau}\right)^n e^{-t/\tau}$$
# which peak at $t = n\tau$ and can be summed with appropriate weights to produce a unit-amplitude step for durations up to $N\tau$.
#
# **Parameters:** $N = 100$ stages, $\tau = 100\,\text{ms}$, so the integration window is $N\tau = 10\,\text{s}$.

# %%
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))
sys.path.append(R'C:\Users\Rlabuser\maxlim\caltech\Caltech-CNS187-WM')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MultipleLocator

from models.feedforward import FeedforwardNetwork
from models.input_patterns import InputPatterns

plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'lines.linewidth': 1.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# %%
# ── Network parameters ──────────────────────────────────────────────────────
N      = 100      # number of stages
tau_ms = 100.0    # time constant (ms)
dt_ms  = 1.0      # simulation timestep (ms)
T_ms   = 15_000   # total simulation duration (ms)

# ── Equal-weight network (default weights = ones) ───────────────────────────
net_eq = FeedforwardNetwork(N=N, tau=tau_ms, dt=dt_ms, max_t=T_ms)
t_sec  = net_eq.t  # time axis in seconds, shape (T,)

# ── Optimal-weight network (fit weights to unit step on [0, N*tau]) ─────────
net_opt       = FeedforwardNetwork(N=N, tau=tau_ms, dt=dt_ms, max_t=T_ms)
T_fit_ms      = N * tau_ms                              # integration window: 10,000 ms
x_impulse_fit = InputPatterns.impulse(T_ms=T_fit_ms, dt_ms=dt_ms)
target_fit    = np.ones(round(T_fit_ms / dt_ms))        # unit step over that window
net_opt.fit_weights(x_impulse_fit, target_fit, weight_limit=5.0)

# ── Panel B: basis functions and impulse responses ───────────────────────────
n_shown      = list(range(1, N, 7))
colors_basis = plt.cm.rainbow(np.linspace(0, 1, len(n_shown)))

G_shown   = net_eq.G[n_shown]               # (len(n_shown), T) – pre-computed
r_equal   = net_eq.weights  @ net_eq.G      # (T,) impulse response, equal W
r_optimal = net_opt.weights @ net_opt.G     # (T,) impulse response, optimal W

# ── Panel C: first three basis functions (first 8 tau units) ─────────────────
n_c    = round(8 * tau_ms / dt_ms)          # samples covering 0 to 8*tau (800)
t_hat  = net_eq.t[:n_c] / net_eq.tau        # x-axis in units of tau

g0 = net_eq.G[0, :n_c]                      # e^{-t/tau}
g1 = net_eq.G[1, :n_c]                      # (t/tau) e^{-t/tau}
g2 = net_eq.G[2, :n_c]                      # 0.5*(t/tau)^2 e^{-t/tau}

sum_equal   = g0 + g1 + g2
sum_optimal = g0 + 0.7 * g1 + 2.0 * g2     # weights from paper caption

# ── Panel D: linearity – different pulse amplitudes ──────────────────────────
amplitudes_D = [0.5, 1.0, 2.0]
colors_D     = ['blue', 'red', 'green']
r_D = [net_eq(InputPatterns.impulse(T_ms, dt_ms, amplitude=A))[1]
       for A in amplitudes_D]

# ── Panel E: step → ramp – different step amplitudes ────────────────────────
amplitudes_E = [0.05, 0.1, 0.2]
colors_E     = ['blue', 'red', 'green']
r_E = [net_eq(InputPatterns.step(T_ms, dt_ms, amplitude=A))[1]
       for A in amplitudes_E]

print(f"Integration window: N*tau = {N * net_eq.tau:.1f} s")
print(f"Equal-weight output at t=5s:    {np.interp(5,  t_sec, r_equal):.3f}")
print(f"Equal-weight output at t=10s:   {np.interp(10, t_sec, r_equal):.3f}")
print(f"Optimal-weight output at t=5s:  {np.interp(5,  t_sec, r_optimal):.3f}")
print(f"Optimal-weight output at t=10s: {np.interp(10, t_sec, r_optimal):.3f}")
print(f"Ramp (green, A=0.2) at t=10s:   {np.interp(10, t_sec, r_E[2]):.3f}")

# %% [markdown]
# ## Figure 1 B–E

# %%
fig = plt.figure(figsize=(13, 11))
fig.suptitle('Figure 1B-E: Integration by a Feedforward Network', fontsize=14)

gs_outer = gridspec.GridSpec(
    2, 2, figure=fig,
    height_ratios=[3.2, 2],
    width_ratios=[1.1, 1],
    hspace=0.45, wspace=0.38
)

gs_B = gridspec.GridSpecFromSubplotSpec(
    3, 1, subplot_spec=gs_outer[0, 0],
    hspace=0.55, height_ratios=[0.6, 1.4, 1]
)
ax_b_in    = fig.add_subplot(gs_B[0])
ax_b_basis = fig.add_subplot(gs_B[1])
ax_b_out   = fig.add_subplot(gs_B[2])

gs_C = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=gs_outer[0, 1], hspace=0.62)
ax_c0   = fig.add_subplot(gs_C[0])
ax_c1   = fig.add_subplot(gs_C[1])
ax_c2   = fig.add_subplot(gs_C[2])
ax_csum = fig.add_subplot(gs_C[3])

gs_D = gridspec.GridSpecFromSubplotSpec(
    2, 1, subplot_spec=gs_outer[1, 0],
    hspace=0.5, height_ratios=[0.5, 1]
)
ax_d_in  = fig.add_subplot(gs_D[0])
ax_d_out = fig.add_subplot(gs_D[1])

gs_E = gridspec.GridSpecFromSubplotSpec(
    2, 1, subplot_spec=gs_outer[1, 1],
    hspace=0.5, height_ratios=[0.5, 1]
)
ax_e_in  = fig.add_subplot(gs_E[0])
ax_e_out = fig.add_subplot(gs_E[1])


# ═══════════════════════════════════════════════════════════════════════════
# PANEL B
# ═══════════════════════════════════════════════════════════════════════════

ax_b_in.annotate('', xy=(0.02, 1), xytext=(0.02, 0),
                 xycoords=('data', 'axes fraction'),
                 textcoords=('data', 'axes fraction'),
                 arrowprops=dict(arrowstyle='-', color='red', lw=2))
ax_b_in.axhline(0, color='red', lw=1.5)
ax_b_in.set_xlim(0, 15)
ax_b_in.set_ylim(-0.05, 1.05)
ax_b_in.set_yticks([])
ax_b_in.set_xticks([])
ax_b_in.set_ylabel('Input', labelpad=2)
ax_b_in.spines['bottom'].set_visible(False)
ax_b_in.spines['left'].set_visible(False)
ax_b_in.set_title('B\nIntegration of pulse to step', loc='left', fontweight='bold', fontsize=11)

ax_b_basis.axhline(0, color='k', lw=0.5, alpha=0.3)
for i, (n, color) in enumerate(zip(n_shown, colors_basis)):
    ax_b_basis.plot(t_sec, G_shown[i], color=color, lw=1.2)
ax_b_basis.set_xlim(0, 15)
ax_b_basis.set_ylim(-0.01, 0.42)
ax_b_basis.set_yticks([0, 0.2, 0.4])
ax_b_basis.set_xticks([])
ax_b_basis.set_ylabel('Basis\nfunctions $g_n$', labelpad=2)
ax_b_basis.annotate(
    'Filter input\n$(n{+}1)$ times',
    xy=(0.18, 0.60), xycoords='axes fraction',
    fontsize=8, ha='center', arrowprops=None
)

ax_b_out.axhline(1, color='k', lw=0.8, ls='--', alpha=0.5)
ax_b_out.plot(t_sec, r_equal,   color='k',   lw=1.5, label="$W$'s $= 1$")
ax_b_out.plot(t_sec, r_optimal, color='red', lw=1.5, label="$W$'s optimally fit")
ax_b_out.set_xlim(0, 15)
ax_b_out.set_ylim(-0.05, 1.15)
ax_b_out.set_yticks([0, 0.5, 1])
ax_b_out.set_xticks([0, 5, 10, 15])
ax_b_out.set_xlabel('Time (sec)')
ax_b_out.set_ylabel('Output $r_{out}$', labelpad=2)
ax_b_out.legend(loc='upper right', frameon=False)


# ═══════════════════════════════════════════════════════════════════════════
# PANEL C
# ═══════════════════════════════════════════════════════════════════════════

def _c_style(ax, ylabel, ylim, yticks, show_xlabel=False):
    ax.set_xlim(0, 8)
    ax.set_ylim(ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel, labelpad=2, fontsize=9)
    ax.set_xticks([0, 2, 4, 6, 8])
    if not show_xlabel:
        ax.set_xticklabels([])

ax_c0.plot(t_hat, g0, color='k', lw=1.5)
ax_c0.text(5.5, 0.75, r'$e^{-t}$', fontsize=10)
_c_style(ax_c0, r'$g_0$', (-0.02, 1.08), [0, 0.5, 1])
ax_c0.set_title('C', loc='left', fontweight='bold', fontsize=11)

ax_c1.plot(t_hat, g1, color='k', lw=1.5)
ax_c1.text(4.5, 0.33, r'$t e^{-t}$', fontsize=10)
_c_style(ax_c1, r'$g_1$', (-0.01, 0.44), [0, 0.2, 0.4])

ax_c2.plot(t_hat, g2, color='k', lw=1.5)
ax_c2.text(5, 0.27, r'$\frac{1}{2}t^2 e^{-t}$', fontsize=10)
_c_style(ax_c2, r'$g_2$', (-0.01, 0.44), [0, 0.2, 0.4])

ax_csum.axhline(1, color='k', lw=0.8, ls='--', alpha=0.5)
ax_csum.plot(t_hat, sum_equal,   color='k',   lw=1.5, label=r'$g_0+g_1+g_2$')
ax_csum.plot(t_hat, sum_optimal, color='red', lw=1.5, label=r'$g_0+0.7g_1+2g_2$')
ax_csum.legend(loc='upper right', frameon=False, fontsize=8)
_c_style(ax_csum, 'sum', (-0.05, 1.15), [0, 0.5, 1], show_xlabel=True)
ax_csum.set_xlabel('Time (in units of $\\tau$)')


# ═══════════════════════════════════════════════════════════════════════════
# PANEL D  –  Linearity
# ═══════════════════════════════════════════════════════════════════════════

for A, color in zip(amplitudes_D[::-1], colors_D[::-1]):
    ax_d_in.annotate('', xy=(0.12, A / max(amplitudes_D)),
                     xytext=(0.12, 0),
                     xycoords=('data', 'axes fraction'),
                     textcoords=('data', 'axes fraction'),
                     arrowprops=dict(arrowstyle='-', color=color, lw=2))
    ax_d_in.axhline(0, color=color, lw=1.2, xmin=0.01)
ax_d_in.set_xlim(0, 15)
ax_d_in.set_ylim(-0.05, 1.1)
ax_d_in.set_yticks([])
ax_d_in.set_xticks([])
ax_d_in.set_ylabel('Input', labelpad=2)
ax_d_in.spines['bottom'].set_visible(False)
ax_d_in.spines['left'].set_visible(False)
ax_d_in.set_title('D', loc='left', fontweight='bold', fontsize=11)

for r, color in zip(r_D, colors_D):
    ax_d_out.plot(t_sec, r, color=color, lw=1.5)
ax_d_out.set_xlim(0, 15)
ax_d_out.set_ylim(-0.05, 2.3)
ax_d_out.set_yticks([0, 0.5, 1, 1.5, 2])
ax_d_out.set_xticks([0, 5, 10, 15])
ax_d_out.set_xlabel('Time (sec)')
ax_d_out.set_ylabel('Output $r_{out}$', labelpad=2)


# ═══════════════════════════════════════════════════════════════════════════
# PANEL E  –  Step → Ramp
# ═══════════════════════════════════════════════════════════════════════════

for A, color in zip(amplitudes_E, colors_E):
    ax_e_in.axhline(A, color=color, lw=1.5, xmin=0.01)
ax_e_in.set_xlim(0, 15)
ax_e_in.set_ylim(0, max(amplitudes_E) * 1.5)
ax_e_in.set_yticks([])
ax_e_in.set_xticks([])
ax_e_in.set_ylabel('Input', labelpad=2)
ax_e_in.spines['bottom'].set_visible(False)
ax_e_in.spines['left'].set_visible(False)
ax_e_in.set_title('E\nIntegration of step to ramp', loc='left', fontweight='bold', fontsize=11)

for r, color in zip(r_E, colors_E):
    ax_e_out.plot(t_sec, r, color=color, lw=1.5)
ax_e_out.set_xlim(0, 15)
ax_e_out.set_ylim(-0.05, 2.3)
ax_e_out.set_yticks([0, 0.5, 1, 1.5, 2])
ax_e_out.set_xticks([0, 5, 10, 15])
ax_e_out.set_xlabel('Time (sec)')
ax_e_out.set_ylabel('Output $r_{out}$', labelpad=2)


# ═══════════════════════════════════════════════════════════════════════════
# Save
# ═══════════════════════════════════════════════════════════════════════════
plt.savefig('figures/figure1_BE.png', bbox_inches='tight', dpi=150)
plt.show()
print('Saved to ./figures/figure1_BE.png')

# %% [markdown]
# ## Verification
#
# - **Panel B (equal weights):** output ≈ 1 for $t \in [0, N\tau] = [0, 10]$ s, then decays.
# - **Panel B (optimal weights):** flatter step; weights up to 5× larger for later basis functions.
# - **Panel C sum:** with only 3 terms, $\sum g_n \approx 1$ only for $\hat{t} < 3$, then decays.
# - **Panel D:** step heights exactly proportional to pulse amplitudes (linearity).
# - **Panel E:** ramp slopes proportional to step amplitudes; green ramp reaches ≈ 2 at $t = N\tau = 10$ s.
