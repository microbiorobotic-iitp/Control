"""PDMS_MAG1: restoring-well stiffness from the free return after each pulse.  Overdamped model v = -k_s * (x - x_rest);
k_s [1/s] = slope of return velocity against displacement from the pre-pulse position, along the push direction."""
import glob, json, os
import numpy as np, pandas as pd
ROOT = '/home/lochan/btp/biobr/Control'
rows = []
for run in sorted(glob.glob(os.path.join(ROOT, 'Experiments/20261204_*_protocol_PDMS_MAG1'))):
    for d in sorted(glob.glob(os.path.join(run, '*_step_*'))):
        try:
            case = json.load(open(os.path.join(d, 'protocol.json')))['case']
            c = pd.read_csv(os.path.join(d, 'control.csv')).dropna(subset=['x_px'])
        except Exception:
            continue
        th = np.radians(case['direction_deg']); ux, uy = np.cos(th), -np.sin(th)      # image y points down
        t = c['t_mono'].values; s = (c['x_px'].values - c['x_px'].values[0]) * ux + (c['y_px'].values - c['y_px'].values[0]) * uy
        on = c['pwm_mag'].values > 0
        if not on.any():
            continue
        i_off = np.where(on)[0][-1] + 2                      # skip the switch-off transient frame
        tt, ss = t[i_off:], s[i_off:]
        if len(tt) < 10 or ss[0] < 8:                         # need a real excursion to measure the return
            continue
        v = np.gradient(ss, tt)
        k = -np.polyfit(ss, v, 1)[0]
        rows.append(dict(run=os.path.basename(run)[9:13], t_start=os.path.basename(d)[9:15], coil=case.get('coil'), duty=case['duty'], pulse=case['pulse_s'],
                         excursion_px=round(float(ss[0]), 1), k_s=round(float(k), 2)))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, 'docs/report/figures/pdms_stiffness.csv'), index=False)
print(df.groupby('run').k_s.agg(['median', 'mean', 'std', 'count']).round(2))
print(df.groupby(['run', 'coil']).k_s.median().unstack().round(2))
