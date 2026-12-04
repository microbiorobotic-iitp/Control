"""Physical quantities for the race-track run once the image scale is fixed from the 2 mm channel width.

Inputs (<exp>/analysis/): particle_track_final.csv, channel_width.json, channel_run_summary.json, old_scale_14mm_fov/channel_run_summary.json
Raw: field.csv (coil-model field and gradient at the dish centre; model, not measured).
Outputs: analysis/channel_physics.json, figures/channel_laps_mm.png, figures/channel_speed_mm.png, figures/scale_old_vs_new.png

Fluid is not recorded: water at 20 C is assumed (eta = 1.0 mPa s, rho = 998 kg/m3).  Drag is the free-stream Stokes value
6 pi eta a v, a lower bound: a sphere rolling/sliding on the channel floor feels roughly 2-4x more (wall correction).
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DIR_NAME = {0: '+X', 90: '+Y', 180: '-X', 270: '-Y'}
DIR_COL = {0: '#2f6fdb', 90: '#3a8f5b', 180: '#8a8f98', 270: '#d08a1e'}
ETA, RHO = 1.0e-3, 998.0


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('experiment'); a = ap.parse_args(argv)
    exp = a.experiment; an = os.path.join(exp, 'analysis'); figd = os.path.join(an, 'figures')
    d = pd.read_csv(os.path.join(an, 'particle_track_final.csv'))
    cw = json.load(open(os.path.join(an, 'channel_width.json')))
    S = json.load(open(os.path.join(an, 'channel_run_summary.json')))
    old_p = os.path.join(an, 'old_scale_14mm_fov', 'channel_run_summary.json')
    S_old = json.load(open(old_p)) if os.path.exists(old_p) else None
    um = S['scale_um_per_px']; dia_um = 2 * cw['particle_radius_px_median'] * um; a_m = dia_um / 2 * 1e-6
    t = d.t_mono.values - d.t_mono.iloc[0]
    sm = 7
    xs = d.x.rolling(sm, center=True, min_periods=3).mean(); ys = d.y.rolling(sm, center=True, min_periods=3).mean()
    step_mm = np.hypot(xs.diff(), ys.diff()).fillna(0).values * um / 1000

    # ---- laps: times where the unwrapped lap count passes each whole lap (clockwise -> negative)
    lap = -d.lap.interpolate().values
    marks = [0.0]
    for k in range(1, int(np.floor(np.nanmax(lap))) + 1):
        marks.append(float(t[np.argmax(lap >= k)]))
    frac_last = float(np.nanmax(lap) - np.floor(np.nanmax(lap)))
    if frac_last > 0.9:                       # an almost complete final lap is reported too, flagged with its fraction
        marks.append(float(t[np.nanargmax(lap)]))
    laps = []
    for k in range(len(marks) - 1):
        m = (t >= marks[k]) & (t < marks[k + 1])
        L = float(step_mm[m].sum()); T = marks[k + 1] - marks[k]
        laps.append(dict(lap=k + 1, t_start_s=round(marks[k], 1), duration_s=round(T, 1), path_mm=round(L, 1),
                         mean_speed_mm_s=round(L / T, 3), mean_speed_diam_s=round(L / T * 1000 / dia_um, 2),
                         fraction=round(frac_last, 2) if k + 1 > int(np.floor(np.nanmax(lap))) else 1.0))

    # ---- per commanded direction (coils on)
    on = d[(d.coils_on == 1) & d.speed_um_s.notna()].copy()
    on['cmd'] = on.dir_sp.round().astype(int) % 360
    fld = pd.read_csv(os.path.join(exp, 'field.csv'))
    ctl = pd.read_csv(os.path.join(exp, 'control.csv'), usecols=['t_mono', 'source_frame_index', 'dir_sp', 'pwm_mag', 'enabled'])
    fld = fld.merge(ctl, on='t_mono', how='left')
    fld = fld[(fld.pwm_mag > 0) & (fld.enabled == 1)]
    fld['cmd'] = fld.dir_sp.round().astype(int) % 360
    per = {}
    for k, g in on.groupby('cmd'):
        v = g.speed_um_s * 1e-6
        f = fld[fld.cmd == k]
        per[DIR_NAME[k]] = dict(seconds=round(len(g) / 30.7, 1), median_speed_mm_s=round(float(v.median() * 1e3), 3),
                                mean_speed_mm_s=round(float(v.mean() * 1e3), 3), p90_speed_mm_s=round(float(v.quantile(.9) * 1e3), 3),
                                median_speed_diam_s=round(float(v.median() * 1e6 / dia_um), 2),
                                stokes_drag_nN_at_median=round(float(6 * np.pi * ETA * a_m * v.median() * 1e9), 2),
                                stokes_drag_nN_at_p90=round(float(6 * np.pi * ETA * a_m * v.quantile(.9) * 1e9), 2),
                                model_B_mT_dish_centre=round(float(f.b_mag_mT.median()), 2) if len(f) else None,
                                model_gradB_mT_per_mm_dish_centre=round(float(np.hypot(f.grad_bmag_x, f.grad_bmag_y).median()), 3) if len(f) else None)
    v_all = on.speed_um_s * 1e-6
    P = dict(scale_um_per_px=um, scale_from='2 mm channel width (channel_width.json)',
             channel_width_mm_nominal=2.0, channel_width_mm_p10_p90=[round(x * um / 1000, 2) for x in cw['lumen_width_px_p10_p90']],
             field_of_view_mm=cw['field_of_view_mm'],
             particle_diameter_mm=round(dia_um / 1000, 3),
             particle_diameter_mm_iqr=[round(2 * r * um / 1000, 3) for r in cw['particle_radius_px_iqr']],
             particle_to_channel_width=cw['particle_to_channel_width'],
             total_path_mm=round(float(step_mm.sum()), 1), duration_s=S['seconds'], laps_unwrapped=round(float(np.nanmax(lap)), 2), laps=laps,
             lap_path_mm_median_full_laps=round(float(np.median([l['path_mm'] for l in laps if l['fraction'] == 1.0])), 1),
             coils_on_median_speed_mm_s=round(float(v_all.median() * 1e3), 3), coils_on_mean_speed_mm_s=round(float(v_all.mean() * 1e3), 3),
             peak_speed_mm_s_p99=round(float(v_all.quantile(.99) * 1e3), 2),
             reynolds_median=float('%.3g' % (RHO * v_all.median() * 2 * a_m / ETA)),
             reynolds_p99=float('%.3g' % (RHO * v_all.quantile(.99) * 2 * a_m / ETA)),
             stokes_drag_nN_median=round(float(6 * np.pi * ETA * a_m * v_all.median() * 1e9), 2),
             stokes_drag_nN_p99=round(float(6 * np.pi * ETA * a_m * v_all.quantile(.99) * 1e9), 2),
             per_direction=per,
             assumptions=['fluid: water at 20 C (eta 1.0 mPa s, rho 998 kg/m3), not recorded',
                          'drag: free-stream Stokes 6 pi eta a v, a lower bound; near the channel floor the drag is ~2-4x larger',
                          'B and grad B: coil model at the dish centre (no position calibration in the live run), not measured'])
    if S_old:
        f_ = um / S_old['scale_um_per_px']
        P['change_vs_old_scale'] = dict(old_um_per_px=S_old['scale_um_per_px'], new_um_per_px=um, factor=round(f_, 3),
                                        note='every length and speed in mm is multiplied by this factor; times, laps, directions are unchanged')
    json.dump(P, open(os.path.join(an, 'channel_physics.json'), 'w'), indent=1)
    print(json.dumps(P, indent=1))

    plt.rcParams.update({'font.size': 10, 'figure.dpi': 150})
    # laps
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    nm = [f'lap {l["lap"]}' + ('' if l['fraction'] == 1.0 else f'\n({l["fraction"]:.2f} lap)') for l in laps]
    for ax, key, lab, col in zip(axs, ('duration_s', 'path_mm', 'mean_speed_mm_s'), ('lap time [s]', 'path length [mm]', 'mean speed [mm/s]'),
                                 ('#8a8f98', '#2f6fdb', '#3a8f5b')):
        vals = [l[key] for l in laps]; ax.bar(nm, vals, color=col)
        for i, v in enumerate(vals):
            ax.text(i, v, f'{v:.2f}' if v < 10 else f'{v:.1f}', ha='center', va='bottom', fontsize=9)
        ax.set_ylabel(lab); ax.margins(y=0.15)
    fig.suptitle(f'Laps around the 2 mm race-track channel (scale {um:.2f} um/px from the channel width)', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(figd, 'channel_laps_mm.png'), bbox_inches='tight'); plt.close(fig)

    # speed in mm/s and particle diameters per second, with Stokes drag axis
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    names = [n for n in ('+X', '-X', '+Y', '-Y') if n in per]
    code = {v: k for k, v in DIR_NAME.items()}
    data = [on[on.cmd == code[n]].speed_um_s / 1000 for n in names]
    bp = axs[0].boxplot(data, labels=[f'{n}\n{per[n]["seconds"]} s' for n in names], showfliers=False, patch_artist=True)
    for b, n in zip(bp['boxes'], names):
        b.set_facecolor(DIR_COL[code[n]]); b.set_alpha(0.5)
    axs[0].set_ylabel('speed [mm/s]'); axs[0].set_title('Speed with each coil on (duty 1.0)')
    sec = axs[0].secondary_yaxis('right', functions=(lambda v: v * 1000 / dia_um, lambda b: b * dia_um / 1000))
    sec.set_ylabel('particle diameters / s')
    ax = axs[1]
    bins = np.linspace(0, float(v_all.quantile(.99) * 1e3), 40)
    for n, dd in zip(names, data):
        ax.hist(dd, bins=bins, histtype='step', lw=1.5, color=DIR_COL[code[n]], label=n, density=True)
    ax.set_xlabel('speed [mm/s]'); ax.set_ylabel('density'); ax.legend(fontsize=8)
    sec2 = ax.secondary_xaxis('top', functions=(lambda v: 6 * np.pi * ETA * a_m * v * 1e-3 * 1e9, lambda F: F / (6 * np.pi * ETA * a_m * 1e-3 * 1e9)))
    sec2.set_xlabel('free-stream Stokes drag [nN] (water, lower bound)')
    fig.tight_layout(); fig.savefig(os.path.join(figd, 'channel_speed_mm.png'), bbox_inches='tight'); plt.close(fig)

    # old vs new
    if S_old:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        keys = [('path_length_mm', 'total path [mm]', 1), ('mean_speed_um_s_coils_on', 'mean speed [mm/s]', 1e-3),
                ('median_speed_um_s_coils_on', 'median speed [mm/s]', 1e-3)]
        xo = np.arange(len(keys)); w_ = 0.38
        ov = [S_old[k] * s for k, _, s in keys]; nv = [S[k] * s for k, _, s in keys]
        ax2 = ax.twinx()
        for i, (o, n_) in enumerate(zip(ov, nv)):
            tgt = ax if i == 0 else ax2
            tgt.bar(i - w_ / 2, o, w_, color='#c8463d', alpha=0.6, label='old: 14 mm across 640 px' if i == 0 else None)
            tgt.bar(i + w_ / 2, n_, w_, color='#2f6fdb', label='new: 2 mm channel width' if i == 0 else None)
            tgt.text(i - w_ / 2, o, f'{o:.3g}', ha='center', va='bottom', fontsize=8); tgt.text(i + w_ / 2, n_, f'{n_:.3g}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(xo); ax.set_xticklabels([l for _, l, _ in keys]); ax.set_ylabel('mm'); ax2.set_ylabel('mm/s')
        ax.margins(y=0.15); ax2.margins(y=0.15)
        ax.legend(fontsize=8, loc='upper right')
        ax.set_title(f'Effect of the scale correction: {S_old["scale_um_per_px"]:.2f} -> {um:.2f} um/px (x{um / S_old["scale_um_per_px"]:.3f})')
        fig.tight_layout(); fig.savefig(os.path.join(figd, 'scale_old_vs_new.png'), bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    sys.exit(main())
