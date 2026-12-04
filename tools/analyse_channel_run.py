"""Analysis of the race-track run (moving view): final particle trajectory in channel coordinates, laps, speed, response to the
commanded direction, and a comparison with the live tracker's positions.

Inputs (in <experiment>/analysis/): track_dp.csv (particle in image coords), view_corrected.csv (drift-corrected view motion),
mosaic_corrected.png + mosaic_origin.npy.  Raw files: control.csv, frames.csv.
Outputs: analysis/particle_track_final.csv, analysis/channel_run_summary.json, analysis/figures/*.png
"""
import argparse, json, os, sys
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DIR_NAME = {0: '+X', 90: '+Y', 180: '-X', 270: '-Y'}
DIR_COL = {0: '#2f6fdb', 90: '#3a8f5b', 180: '#8a8f98', 270: '#d08a1e'}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('experiment')
    ap.add_argument('--um-per-px', type=float, default=14000 / 640, help='scale (default: operator-stated 14 mm field of view)')
    ap.add_argument('--scale-source', default='operator-stated 14 mm field of view (cross-check: channel ~90 px wall-centre to wall-centre for 2 mm)')
    ap.add_argument('--smooth', type=int, default=7, help='frames for the speed smoothing window')
    a = ap.parse_args(argv)
    exp = a.experiment
    an = os.path.join(exp, 'analysis'); figd = os.path.join(an, 'figures'); os.makedirs(figd, exist_ok=True)
    tr = pd.read_csv(os.path.join(an, 'track_dp.csv'))
    vc = pd.read_csv(os.path.join(an, 'view_corrected.csv'))
    ctl = pd.read_csv(os.path.join(exp, 'control.csv'))
    um = a.um_per_px

    # ---- particle in channel (dish) coordinates with the drift-corrected view motion
    d = tr[['frame_index', 'source_frame_index', 't_mono', 'status', 'score', 'img_x', 'img_y']].copy()
    d['cam_x'] = vc.cam_x.values; d['cam_y'] = vc.cam_y.values
    d['x'] = d.img_x - d.cam_x; d['y'] = d.img_y - d.cam_y          # measured
    gap = d.x.isna(); run = (gap != gap.shift()).cumsum(); rl = gap.groupby(run).transform('sum')
    fill = gap & (rl <= 10)
    d['x'] = d.x.where(~fill, d.x.interpolate(limit_area='inside')); d['y'] = d.y.where(~fill, d.y.interpolate(limit_area='inside'))
    d['interpolated'] = (fill & d.x.notna()).astype(int)
    t = d.t_mono.values
    xs = d.x.rolling(a.smooth, center=True, min_periods=3).mean(); ys = d.y.rolling(a.smooth, center=True, min_periods=3).mean()
    d['vx'] = np.gradient(xs, t); d['vy'] = np.gradient(ys, t)
    d['speed_px_s'] = np.hypot(d.vx, d.vy); d['speed_um_s'] = d.speed_px_s * um
    d['motion_dir_deg'] = (np.degrees(np.arctan2(-d.vy, d.vx)) + 360) % 360            # image y down -> CCW from +X
    # ---- commands and live tracker, aligned on the camera frame counter
    c = ctl[['source_frame_index', 'armed', 'enabled', 'reason', 'dir_sp', 'pwm_mag', 'x_px', 'y_px',
             'duty_xplus', 'duty_xminus', 'duty_yplus', 'duty_yminus']].rename(columns={'x_px': 'live_x', 'y_px': 'live_y'})
    d = d.merge(c, on='source_frame_index', how='left')
    d['coils_on'] = ((d.pwm_mag > 0) & (d.enabled == 1)).astype(int)
    d['wall_guard'] = d.reason.fillna('').str.startswith('wall guard').astype(int)
    d['live_err_px'] = np.hypot(d.live_x - d.img_x, d.live_y - d.img_y)
    # ---- laps: unwrapped angle of the position around the track centre
    cx, cy = np.nanmedian(d.x), np.nanmedian(d.y)
    ang = np.unwrap(np.arctan2(-(d.y - cy).interpolate().bfill().ffill(), (d.x - cx).interpolate().bfill().ffill()))
    d['lap'] = (ang - ang[0]) / (2 * np.pi)
    d['x_mm'] = d.x * um / 1000; d['y_mm'] = d.y * um / 1000
    d.to_csv(os.path.join(an, 'particle_track_final.csv'), index=False)

    # ---- summary
    v = d.dropna(subset=['x'])
    path_px = float(np.nansum(np.hypot(np.diff(xs.values), np.diff(ys.values))))
    on = d[(d.coils_on == 1) & d.speed_px_s.notna()]
    dirs = {}
    for k, g in on.groupby(on.dir_sp.round().astype(int) % 360):
        err = ((g.motion_dir_deg - k + 180) % 360) - 180
        moving = g[g.speed_px_s > 5]
        e2 = ((moving.motion_dir_deg - k + 180) % 360) - 180
        dirs[DIR_NAME.get(k, str(k))] = dict(frames=int(len(g)), seconds=round(float(len(g)) / 30.7, 1),
                                             median_speed_um_s=round(float(g.speed_um_s.median()), 1), p90_speed_um_s=round(float(g.speed_um_s.quantile(0.9)), 1),
                                             frames_moving_gt5px_s=int(len(moving)),
                                             median_abs_dir_error_deg_when_moving=round(float(np.abs(e2).median()), 1) if len(moving) else None,
                                             within_45deg_when_moving=round(float((np.abs(e2) <= 45).mean()), 2) if len(moving) else None)
    live_valid = d.live_x.notna()
    S = dict(frames=int(len(d)), seconds=round(float(t[-1] - t[0]), 1), frames_with_position=int(d.x.notna().sum()),
             measured=int((d.status == 'tracked').sum()), interpolated=int(d.interpolated.sum()),
             laps=round(float(d.lap.dropna().iloc[-1]), 2), path_length_px=round(path_px), path_length_mm=round(path_px * um / 1000, 1),
             mean_speed_um_s_coils_on=round(float(on.speed_um_s.mean()), 1), median_speed_um_s_coils_on=round(float(on.speed_um_s.median()), 1),
             scale_um_per_px=um, scale_source=a.scale_source,
             commanded=dirs, duty=float(d.pwm_mag.max()),
             wall_guard_frames=int(d.wall_guard.sum()),
             live_tracker=dict(frames_with_position=int(live_valid.sum()),
                               within_10px_of_true=int((d.live_err_px <= 10).sum()),
                               fraction_of_frames_correct=round(float((d.live_err_px <= 10).sum() / len(d)), 3),
                               median_error_px_when_reporting=round(float(d.live_err_px[live_valid].median()), 1)))
    json.dump(S, open(os.path.join(an, 'channel_run_summary.json'), 'w'), indent=1)
    print(json.dumps(S, indent=1))

    # ---- figures
    plt.rcParams.update({'font.size': 10, 'figure.dpi': 150})
    mos = cv2.imread(os.path.join(an, 'mosaic_corrected.png'), cv2.IMREAD_GRAYSCALE)
    x0, y0 = np.load(os.path.join(an, 'mosaic_origin.npy'))
    fig, ax = plt.subplots(figsize=(7.5, 8.2))
    ax.imshow(mos, cmap='gray', vmin=0, vmax=255)
    sc = ax.scatter(v.x - x0, v.y - y0, c=v.t_mono - t[0], s=2, cmap='viridis')
    ax.plot(v.x.iloc[0] - x0, v.y.iloc[0] - y0, 'o', ms=9, mfc='none', mec='red', mew=2)
    ax.text(v.x.iloc[0] - x0 + 14, v.y.iloc[0] - y0, 'start', color='red', fontweight='bold')
    px = 2000 / um
    ax.plot([60, 60 + px], [mos.shape[0] - 40] * 2, 'k-', lw=4); ax.text(60 + px / 2, mos.shape[0] - 52, '2 mm', ha='center', fontweight='bold')
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02); cb.set_label('time [s]')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'Particle path in channel coordinates over a stitched view of the track\n{S["laps"]:.2f} laps, {S["path_length_mm"]:.0f} mm path, {S["seconds"]:.0f} s')
    fig.savefig(os.path.join(figd, 'channel_path_on_mosaic.png'), bbox_inches='tight'); plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1, 0.5]))
    tt = d.t_mono - t[0]
    for k in sorted(DIR_NAME):
        m = (d.dir_sp.round() % 360 == k) & (d.coils_on == 1)
        axs[0].fill_between(tt, 0, 1, where=m, transform=axs[0].get_xaxis_transform(), color=DIR_COL[k], alpha=0.15, lw=0, label=f'coil {DIR_NAME[k]} on')
    axs[0].plot(tt, d.speed_um_s, color='k', lw=0.6)
    axs[0].set_ylabel('speed [um/s]'); axs[0].legend(ncol=4, fontsize=8, loc='upper right')
    axs[0].set_title('Particle speed in the channel (background: which coil was on)')
    axs[1].plot(tt, d.lap, color='#2f6fdb'); axs[1].set_ylabel('laps (unwrapped)'); axs[1].grid(alpha=0.3)
    axs[2].fill_between(tt, 0, d.wall_guard, step='mid', color='#c8463d', alpha=0.6, label='wall guard cut the coils (live tracker false edge position)')
    axs[2].fill_between(tt, 0, -(d.x.isna()).astype(int), step='mid', color='#8a8f98', alpha=0.6, label='no particle position (out of view / hidden)')
    axs[2].set_yticks([]); axs[2].legend(fontsize=8, loc='upper right', ncol=2); axs[2].set_xlabel('time [s]')
    fig.savefig(os.path.join(figd, 'channel_speed_laps.png'), bbox_inches='tight'); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    names = [k for k in ('+X', '-X', '+Y', '-Y') if k in dirs]
    data = [on[(on.dir_sp.round().astype(int) % 360) == {v_: k_ for k_, v_ in DIR_NAME.items()}[nm]].speed_um_s.dropna() for nm in names]
    axs[0].boxplot(data, labels=[f'{nm}\n({dirs[nm]["seconds"]} s)' for nm in names], showfliers=False)
    axs[0].set_ylabel('speed [um/s]'); axs[0].set_title('Speed while each coil was on (duty 1.0)')
    for nm, col in zip(names, [DIR_COL[{v_: k_ for k_, v_ in DIR_NAME.items()}[nm]] for nm in names]):
        k = {v_: k_ for k_, v_ in DIR_NAME.items()}[nm]
        g = on[((on.dir_sp.round().astype(int) % 360) == k) & (on.speed_px_s > 5)]
        e = ((g.motion_dir_deg - k + 180) % 360) - 180
        axs[1].hist(e, bins=np.arange(-180, 181, 15), histtype='step', lw=1.5, color=col, label=nm)
    axs[1].set_xlabel('motion direction minus commanded direction [deg]'); axs[1].set_ylabel('frames'); axs[1].legend(fontsize=8)
    axs[1].set_title('Direction fidelity (moving frames): the channel constrains the path')
    fig.savefig(os.path.join(figd, 'channel_direction_response.png'), bbox_inches='tight'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(tt, d.live_err_px.clip(upper=400), '.', ms=1.5, color='#c8463d', label='live tracker error vs true particle [px]')
    ax.set_yscale('symlog', linthresh=10); ax.axhline(10, color='k', lw=0.6, ls='--')
    ax.set_xlabel('time [s]'); ax.set_ylabel('error [px]'); ax.legend(fontsize=8)
    ax.set_title(f'Live tracker during the run: correct (within 10 px) in only {S["live_tracker"]["fraction_of_frames_correct"] * 100:.0f} % of frames')
    fig.savefig(os.path.join(figd, 'live_tracker_error.png'), bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    sys.exit(main())
