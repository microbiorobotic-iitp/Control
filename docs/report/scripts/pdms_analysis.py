"""PDMS_MAG1 campaign analysis: all protocol runs of the particle, per-coil duty -> speed, fits with 95 % CI, figures."""
import glob, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/home/lochan/btp/biobr/Control'
sys.path.insert(0, ROOT)
from evaluation_gui.magnetic_analysis import fit  # noqa: E402

OUT = os.path.join(ROOT, 'docs/report/figures')
UM = 14000.0 / 640.0          # um per px from the operator-stated 14 mm field of view
COL = {'xplus': '#2f6fdb', 'xminus': '#8a8f98', 'yplus': '#3a8f5b', 'yminus': '#d08a1e'}
LBL = {'xplus': '+X (D3)', 'xminus': '-X (D10)', 'yplus': '+Y (D9)', 'yminus': '-Y (D11)'}

runs = sorted(glob.glob(os.path.join(ROOT, 'Experiments/*_protocol_PDMS_MAG1')))
rows = []
for r in runs:
    p = os.path.join(r, 'protocol_summary.csv')
    if not os.path.isfile(p):
        continue
    s = pd.read_csv(p)
    s['run'] = os.path.basename(r)[:15]
    args = json.load(open(os.path.join(r, 'protocol_summary.json'))).get('args', {})
    s['pulse_s_arg'] = args.get('pulse')
    rows.append(s)
S = pd.concat(rows, ignore_index=True)
st = S[(S['type'] == 'step') & S['dir'].notna() & S['aborted'].isna()].copy()
st['pulse'] = st['pulse_s'].astype(float)
st_all = st.copy()
st = st[st['run'].str.startswith('20261204_105118')].copy()   # main characterisation: run 2 (complete, before the dish drifted)
st_all['tail_um_s'] = st_all['tail_speed_px_s'] * UM
st['tail_um_s'] = st['tail_speed_px_s'] * UM
st['peak_um_s'] = st['peak_speed_px_s'] * UM
print('runs', [os.path.basename(r) for r in runs], 'recorded steps', len(st))

tab = st.groupby(['coil', 'duty']).agg(n=('tail_um_s', 'size'), mean=('tail_um_s', 'mean'), std=('tail_um_s', 'std'),
                                       peak=('peak_um_s', 'mean'), perp=('disp_perp_px', 'mean'), brk=('breakaway_s', 'median')).reset_index()
tab.to_csv(os.path.join(OUT, 'pdms_table.csv'), index=False)

fits = {}
for coil, g in st.groupby('coil'):
    g = g[g['tail_um_s'] > 0]
    if len(g) >= 4:
        fits[coil] = dict(power=fit(g['duty'], g['tail_um_s'], 'power'), square=fit(g['duty'], g['tail_um_s'], 'proportional') if False else None, n=len(g))
json.dump({k: {'n': v['n'], 'power': {kk: vv for kk, vv in v['power'].items() if kk in ('coefficients', 'r2', 'n', 'rmse')}} for k, v in fits.items()},
          open(os.path.join(OUT, 'pdms_fits.json'), 'w'), indent=1, default=float)
for k, v in fits.items():
    c = v['power']['coefficients']
    print(k, 'n', v['n'], 'k', round(c['k']['value'], 1), 'exp', round(c['n (exponent)']['value'], 2), c['n (exponent)']['ci95'], 'R2', round(v['power']['r2'], 3))

# figure 1: duty vs steady speed per coil, mean +- std, power fits
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
fig, ax = plt.subplots(figsize=(7.5, 4.6))
uu = np.linspace(0.18, 1.02, 100)
for coil in ('xplus', 'xminus', 'yplus', 'yminus'):
    t = tab[tab['coil'] == coil]
    if t.empty:
        continue
    ax.errorbar(t['duty'], t['mean'], yerr=t['std'].fillna(0), fmt='o', color=COL[coil], capsize=3, ms=5, label=f'{LBL[coil]} (n={int(t["n"].sum())})')
    if coil in fits:
        c = fits[coil]['power']['coefficients']
        k, e = c['k']['value'], c['n (exponent)']['value']
        ax.plot(uu, k * uu ** e, '-', color=COL[coil], lw=1, alpha=0.8)
        ax.text(1.03, k * 1.0 ** e, f'{k:.0f} u^{e:.2f}', color=COL[coil], fontsize=8, va='center')
ax.set_xlabel('PWM duty u (single coil)'); ax.set_ylabel('steady speed [um/s]  (14 mm field of view)')
ax.set_xlim(0.15, 1.18)
ax.set_title('PDMS_MAG1 run 2 (10:51): steady speed rises as u^1.5-1.9; +X is strongest')
ax.legend(fontsize=8, loc='upper left')
fig.savefig(os.path.join(OUT, 'pdms_duty_speed.png'), bbox_inches='tight'); plt.close(fig)

# figure 2: repeatability (each repetition as a dot), log-log
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for coil, g in st.groupby('coil'):
    g = g[g['tail_um_s'] > 0]
    ax.loglog(g['duty'], g['tail_um_s'], 'o', color=COL[coil], ms=4, alpha=0.75, label=LBL[coil])
ax.loglog(uu, 2000 * uu ** 2, 'k--', lw=0.8, label='slope 2 (reference)')
ax.set_xlabel('duty'); ax.set_ylabel('steady speed [um/s]'); ax.legend(fontsize=8)
ax.set_title('Run 2, every repetition, log-log (dashed: slope 2 reference)')
fig.savefig(os.path.join(OUT, 'pdms_loglog.png'), bbox_inches='tight'); plt.close(fig)
print(tab.round(1).to_string())

# figure 3: effect of pulse length (same coil, same duty)
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=False)
for ax, coil in zip(axs, ('xplus', 'xminus', 'yplus')):
    g = st_all[st_all['coil'] == coil]
    for pl, mk in ((1.0, 's'), (1.5, 'o'), (3.0, '^')):
        h = g[np.isclose(g['pulse'], pl)].groupby('duty')['tail_um_s'].agg(['mean', 'std'])
        if len(h):
            ax.errorbar(h.index, h['mean'], yerr=h['std'].fillna(0), fmt=mk + '-', ms=4, capsize=2, lw=1, color=COL[coil], alpha=0.35 + 0.2 * pl, label=f'{pl:.1f} s pulse')
    ax.set_title(LBL[coil]); ax.set_xlabel('duty'); ax.legend(fontsize=7)
axs[0].set_ylabel('speed in last 0.5 s of pulse [um/s]')
fig.suptitle('Longer pulses give higher end-of-pulse speed: 1 s is too short to reach steady state', fontsize=10, y=1.03)
fig.savefig(os.path.join(OUT, 'pdms_pulse_length.png'), bbox_inches='tight'); plt.close(fig)
st_all.to_csv(os.path.join(OUT, 'pdms_all_steps.csv'), index=False)


# figure 4: drift over the session - peak speed per run (same settings) and well stiffness
ref = {'run 2  10:51': '20261204_105118', 'run 5  11:13': '20261204_111342', 'run 6  11:29': '20261204_112910'}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
shades = [1.0, 0.6, 0.3]
for (name, rid), a in zip(ref.items(), shades):
    g = st_all[st_all['run'].str.startswith(rid) & (st_all['coil'] == 'xplus')].groupby('duty')['peak_speed_px_s'].agg(['mean', 'std']) * UM
    axs[0].errorbar(g.index, g['mean'], yerr=g['std'].fillna(0), fmt='o-', color='#2f6fdb', alpha=a, capsize=3, label=name)
axs[0].set_xlabel('duty (+X coil, 1.5 s pulses)'); axs[0].set_ylabel('peak speed [um/s]'); axs[0].legend(fontsize=8)
axs[0].set_title('same settings, lower peak speed later in the session', fontsize=10)
k = pd.read_csv(os.path.join(OUT, 'pdms_stiffness.csv'), dtype={'run': str})
k = k[k['run'] != '1048']
order = sorted(k['run'].unique())
data = [k[k['run'] == r]['k_s'].clip(-1, 4) for r in order]
axs[1].boxplot(data, labels=[f"{r[:2]}:{r[2:]}" for r in order], showfliers=False)
for i, d in enumerate(data, 1):
    axs[1].plot(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)), d, '.', color='#8a8f98', ms=3)
axs[1].set_xlabel('run start time (UTC)'); axs[1].set_ylabel('restoring stiffness k_s [1/s]')
axs[1].set_title('restoring well stiffens about 4x in 40 min', fontsize=10)
fig.suptitle('PDMS_MAG1 response drift on 4 Dec 2026: coils were not hot; the dish (liquid / meniscus) is the likely cause', fontsize=10, y=1.03)
fig.savefig(os.path.join(OUT, 'pdms_drift.png'), bbox_inches='tight'); plt.close(fig)
print('drift figure ok')
