"""Report figures from the real logs / datasets (no simulated numbers unless stated in the caption)."""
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


# ---- 1. microscope view of FE1 with rest position and coil directions --------------------------------
d = case_dir('FE1_idle')
f = frame(d, 0)
ctl = pd.read_csv(os.path.join(d, 'control.csv')).dropna(subset=['x_px'])
x0, y0 = ctl['x_px'].iloc[0], ctl['y_px'].iloc[0]
fig, ax = plt.subplots(figsize=(7, 5.4))
ax.imshow(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
ax.add_patch(plt.Circle((x0, y0), 16, fill=False, ec='#ff3b30', lw=1.8))
ax.annotate('FE1 iron particle\n(R about 6 px, rest position)', (x0 + 16, y0 + 8), (x0 + 40, y0 + 190), color='#ff3b30',
            arrowprops=dict(arrowstyle='->', color='#ff3b30'), fontsize=10, fontweight='bold')
h, w = f.shape[:2]
for txt, xy, ha in (('+X coil  ->', (w - 8, h / 2), 'right'), ('<-  -X coil', (8, h / 2), 'left')):
    ax.text(*xy, txt, color='white', ha=ha, va='center', fontsize=10, bbox=dict(fc='black', alpha=0.55, lw=0))
ax.text(w / 2, 14, '+Y coil side (image top)', color='white', ha='center', va='top', fontsize=10, bbox=dict(fc='black', alpha=0.55, lw=0))
ax.text(w / 2, h - 10, '-Y coil side (image bottom)', color='white', ha='center', va='bottom', fontsize=10, bbox=dict(fc='black', alpha=0.55, lw=0))
ax.set_xlabel('x [px]'); ax.set_ylabel('y [px] (image y points down)')
ax.set_title('USB microscope view, 640 x 480, idle case of run 4 (2026-11-14)')
save(fig, 'fe1_view.png')

# zoomed crop
crop = f[int(y0) - 40:int(y0) + 40, int(x0) - 60:int(x0) + 60]
fig, ax = plt.subplots(figsize=(4.5, 3))
ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), extent=(int(x0) - 60, int(x0) + 60, int(y0) + 40, int(y0) - 40))
ax.set_title('FE1 close-up (raw lossless frame)'); ax.set_xlabel('x [px]'); ax.set_ylabel('y [px]')
save(fig, 'fe1_crop.png')

# ---- 2. trajectories of the duty-0.10 steps on the first frame ----------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.6))
bg = frame(case_dir('step_d000_u0.10_r1'), 0)
ax.imshow(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
for suf in ('step_d000_u0.10_r1', 'step_d000_u0.10_r2', 'step_d270_u0.10_r1', 'step_d270_u0.10_r2', 'step_d180_u0.10_r1', 'step_d180_u0.10_r2'):
    dd = case_dir(suf)
    p = json.load(open(os.path.join(dd, 'protocol.json')))['case']
    c = pd.read_csv(os.path.join(dd, 'control.csv')).dropna(subset=['x_px'])
    on = c['pwm_mag'] > 0
    col = COIL_COL[p['coil']]
    ax.plot(c['x_px'], c['y_px'], '-', color=col, lw=1, alpha=0.6)
    ax.plot(c.loc[on, 'x_px'], c.loc[on, 'y_px'], '.', color=col, ms=3, label=f"{COIL_LBL[p['coil']]}, rep {p['rep']}" if p['rep'] == 1 else None)
ax.set_xlim(300, 470); ax.set_ylim(150, 50)
ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
ax.set_title('FE1 paths, duty 0.10 steps (dots = coil on, line = whole record incl. drift back)')
ax.set_xlabel('x [px]'); ax.set_ylabel('y [px]')
save(fig, 'fe1_paths_010.png')

# ---- 3. step response (speed) for +X 0.10 ---------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
for ax, suf in zip(axs, ('step_d000_u0.10_r1', 'step_d270_u0.10_r1', 'step_d180_u0.10_r1')):
    dd = case_dir(suf)
    p = json.load(open(os.path.join(dd, 'protocol.json')))['case']
    c = pd.read_csv(os.path.join(dd, 'control.csv'))
    t = c['t_mono'] - c['t_mono'].iloc[0]
    ax.axvspan(t[c['pwm_mag'] > 0].min(), t[c['pwm_mag'] > 0].max(), color=COIL_COL[p['coil']], alpha=0.12, lw=0)
    ax.plot(t, c['speed_along'], color=COIL_COL[p['coil']], lw=1.4)
    ax.axhline(0, color='k', lw=0.6)
    ax.set_title(f"{COIL_LBL[p['coil']]}, duty 0.10"); ax.set_xlabel('time [s]')
axs[0].set_ylabel('speed along command [px/s]')
fig.suptitle('Open-loop duty steps on FE1 (shaded = coil on); negative after the pulse = meniscus pulling back', fontsize=10, y=1.06)
save(fig, 'fe1_step_speed.png')

# ---- 4. duty vs steady / peak speed per coil --------------------------------------------------------------
s = pd.read_csv(os.path.join(RUN, 'protocol_summary.csv'))
st = s[(s['type'] == 'step') & s['dir'].notna()].copy()
st['coil'] = st['coil'].astype(str)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for coil in ('xplus', 'yminus', 'xminus'):
    g = st[st['coil'] == coil]
    axs[0].plot(g['duty'], g['tail_speed_px_s'], 'o', color=COIL_COL[coil], label=COIL_LBL[coil])
    axs[1].plot(g['duty'], g['peak_speed_px_s'], 'o', color=COIL_COL[coil], label=COIL_LBL[coil])
    m = g.groupby('duty')[['tail_speed_px_s', 'peak_speed_px_s']].mean()
    axs[0].plot(m.index, m['tail_speed_px_s'], '-', color=COIL_COL[coil], lw=1)
    axs[1].plot(m.index, m['peak_speed_px_s'], '-', color=COIL_COL[coil], lw=1)
axs[0].set_title('steady speed (last 0.5 s of the pulse)'); axs[1].set_title('peak speed during the pulse')
for ax in axs:
    ax.set_xlabel('PWM duty'); ax.set_ylabel('px/s'); ax.axhline(0, color='k', lw=0.5)
axs[0].legend(fontsize=8)
fig.suptitle('FE1 duty-speed characteristic at the rest position (each dot = one recorded experiment; +Y skipped: no room)', fontsize=10)
save(fig, 'fe1_duty_speed.png')

# ---- 5. ramp ----------------------------------------------------------------------------------------------
r = s[s['type'] == 'ramp'].iloc[0]
pairs = ast.literal_eval(r['metrics'].replace('nan', 'None'))['ramp_pairs']
u = np.array([a for a, b in pairs]); v = np.array([b for a, b in pairs])
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(u, v, '.-', color=COIL_COL['yminus'], ms=3, lw=1)
ax.axvline(0.0332, color=GREY, ls='--', lw=1)
ax.text(0.0345, 200, 'breakaway\nduty 0.033', color=GREY, fontsize=9)
ax.set_xlabel('PWM duty (ramp 0 -> 0.18 over 4 s, -Y coil)'); ax.set_ylabel('speed toward -Y [px/s]')
ax.set_title('FE1 ramp: speed grows sharply as the particle nears the coil')
save(fig, 'fe1_ramp.png')

d = case_dir('ramp_d270_u0.18')
fr = pd.read_csv(os.path.join(d, 'frames.csv'))
idx = [20, 60, 100, 130]
fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
for ax, i in zip(axs, idx):
    im = frame(d, i)
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'frame {i}, t = {fr["t_mono"].iloc[i] - fr["t_mono"].iloc[0]:.2f} s', fontsize=9)
fig.suptitle('Ramp case video (raw frames from video.mkv): the particle is pulled down the image toward the -Y coil, accelerating', fontsize=10)
save(fig, 'fe1_ramp_frames.png')

# ---- 6. grey particle sweep (2026-10-29) ----------------------------------------------------------------
du = np.array([0.05, 0.08, 0.12, 0.20, 0.30, 0.45]); sp = np.array([3.7, 5.8, 7.6, 25.8, 74.5, 166])
uu = np.linspace(0, 0.47, 100)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(du, sp, 'o', color=BLUE, label='measured (tail speed)')
ax.plot(uu, 870 * uu ** 2, '-', color=GREY, label='v = 870 u^2')
ax.set_xlabel('PWM duty u'); ax.set_ylabel('speed [px/s]'); ax.legend(fontsize=9)
ax.set_title('Grey particle, open-loop sweep (2026-10-29): square law')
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
fig.suptitle('Closed-loop velocity steps on the rig (grey particle, setpoint 40 px/s, dashed)', fontsize=10)
save(fig, 'controller_traces.png')

# ---- 8. first hardware drive (iron fragment, 2026-10-29) --------------------------------------------------
cap = cv2.VideoCapture(os.path.join(ROOT, 'logs/drive_test_20261029_171254.mp4'))
ims = []
for i in (5, 40, 75, 110):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, im = cap.read()
    if ok:
        ims.append((i, im))
fig, axs = plt.subplots(1, len(ims), figsize=(11, 2.6))
for ax, (i, im) in zip(axs, ims):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'frame {i}', fontsize=9)
fig.suptitle('First drive test on the real rig (iron fragment, two 1 s pulses at duty 0.10), frames from the recorded video', fontsize=10)
save(fig, 'drive_test_frames.png')
