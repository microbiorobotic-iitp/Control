"""Control-chapter figures from the hwtest logs (October 2026 grey test particle) (no simulated numbers unless stated in the caption)."""
import ast, glob, json, os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/home/lochan/btp/biobr/Control'
OUT = os.path.join(ROOT, 'docs/report/figures')
RUN = os.path.join(ROOT, 'Experiments/20261114_114637_protocol_FE1')
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
BLUE, GREY, RED, GREEN = '#2f6fdb', '#8a8f98', '#c8463d', '#3a8f5b'
COIL_COL = {'xplus': BLUE, 'yminus': '#d08a1e', 'xminus': GREY, 'yplus': GREEN}
COIL_LBL = {'xplus': '+X coil (D3)', 'yminus': '-Y coil (D11)', 'xminus': '-X coil (D10)', 'yplus': '+Y coil (D9)'}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


def case_dir(suffix):
    return [d for d in glob.glob(os.path.join(RUN, '*')) if d.endswith(suffix)][0]


def frame(d, i=0):
    c = cv2.VideoCapture(os.path.join(d, 'video.mkv'))
    c.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = c.read()
    c.release()
    return f


# ---- 6. grey particle sweep (2026-10-29) ----------------------------------------------------------------
du = np.array([0.05, 0.08, 0.12, 0.20, 0.30, 0.45]); sp = np.array([3.7, 5.8, 7.6, 25.8, 74.5, 166])
uu = np.linspace(0, 0.47, 100)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(du, sp, 'o', color=BLUE, label='measured (tail speed)')
ax.plot(uu, 870 * uu ** 2, '-', color=GREY, label='v = 870 u^2')
ax.set_xlabel('PWM duty u'); ax.set_ylabel('speed [px/s]'); ax.legend(fontsize=9)
ax.set_title('Grey test particle, open-loop sweep (2026-10-29): square law')
save(fig, 'grey_sweep.png')

# ---- 7. controller comparison on hardware ----------------------------------------------------------------
rows = [('pid2 / ema\n(new default)', 12.1, 9.5, 14.4, 6), ('smc / hgo\nK 0.03', 18.8, 14.8, 22.8, 2), ('adrc / eso\nomega 12', 19.7, 17.4, 24.7, 4),
        ('pid2 / hgo', 16.7, 12.2, 21.2, 2), ('adaptive / hgo', 26.0, 15.6, 36.5, 2), ('pid / ema\n(legacy)', 26.9, 15.2, 41.7, 6)]
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for i, (n, m, lo, hi, k) in enumerate(rows):
    col = BLUE if n.startswith('pid2 / ema') else GREY
    ax.bar(i, m, color=col, alpha=0.85, width=0.6)
    ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color='k', capsize=4, lw=1)
    ax.text(i, hi + 1, f'{m:.1f}\n(n={k})', ha='center', fontsize=8)
ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=8)
ax.set_ylabel('RMSE of speed [px/s]'); ax.set_ylim(0, 50)
ax.set_title('Hardware: 40 px/s velocity step, 2 s (bars = mean, whiskers = min..max over runs)')
save(fig, 'controller_rmse.png')

# step traces legacy vs pid2
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for name, col, lab in (('step_pid_ema', GREY, 'legacy pid'), ('step_pid2_ema', BLUE, 'pid2')):
    for fpath in sorted(glob.glob(os.path.join(ROOT, f'logs/hwtest/{name}_v40_*.csv'))):
        c = pd.read_csv(fpath)
        on = c[c['mag_sp'] > 0]
        if len(on) < 5:
            continue
        dsp = int(round(on['dir_sp'].iloc[0])) % 360
        ax = axs[0] if dsp == 0 else axs[1]
        t = on['t'] - on['t'].iloc[0]
        ax.plot(t, on['speed_along'], color=col, lw=1.1, alpha=0.8, label=lab)
for ax, tt in zip(axs, ('toward image right (0 deg, meniscus resists)', 'toward image left (180 deg, meniscus helps)')):
    ax.axhline(40, color='k', ls='--', lw=0.8); ax.set_title(tt, fontsize=9); ax.set_xlabel('time since step [s]')
    hdl, lbl = ax.get_legend_handles_labels(); uniq = dict(zip(lbl, hdl)); ax.legend(uniq.values(), uniq.keys(), fontsize=8)
axs[0].set_ylabel('estimated speed [px/s]')
fig.suptitle('Closed-loop velocity steps on the rig (October 2026 grey test particle, setpoint 40 px/s, dashed)', fontsize=10)
save(fig, 'controller_traces.png')

