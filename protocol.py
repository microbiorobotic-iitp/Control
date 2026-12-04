"""
Standard characterization protocol for one magnetic microparticle (scripted, recorded, repeatable).

    python protocol.py --hardware --particle-id FE1 --shape irregular --yes
    python protocol.py --sim --particle-id SIM1 --shape ellipsoidal --yes          # dry run of the protocol itself

What it does (protocol v1, see docs/TEST_PROTOCOL.md):
  0. locate the particle (auto: darkest blob clear of the frame edge; or --roi), lock the tracker, log its size
  1. IDLE       one recording with the coils off (tracker jitter, meniscus drift)
  2. STEPS      for each duty in --duties and each direction 0/90/180/270 deg (single coil each): pre --pre s off,
                --pulse s on, --post s off; direction order chosen by the room available in the frame, so the
                particle is pushed toward the far side first and the opposite case brings it back
  3. RAMP       duty ramped linearly 0 -> --ramp-max over --ramp-seconds toward the direction with most room
Every case is one standard experiment directory (video + frames/control/inputs/events/electrical/field +
manifest) written by the same Recorder the GUI uses, with a protocol.json describing the case.  All cases of
one run live in <experiments-dir>/<utc>_protocol_<particle-id>/, with protocol_summary.csv / .json
(per-case metrics and a duty -> speed fit per direction) and protocol_log.txt.

Safety: the runtime's supervisor and limits apply unchanged; the script adds a watchdog (robot lost > 0.3 s,
or within --margin px of the frame edge -> stop, case marked aborted).  Nothing is energised until the
tracker is locked.  Closed-loop (velocity-mode) cases are NOT part of v1: they need the plant gain this
protocol measures first.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config as C  # noqa: E402
from experiment_gui.experiment_manager import ExperimentManager  # noqa: E402
from experiment_gui.hardware import build_plant  # noqa: E402
from experiment_gui.magnetic_field import FieldEstimator  # noqa: E402
from experiment_gui.recording import Recorder  # noqa: E402
from microctl.commands import Command  # noqa: E402
from shared.data_schema import FILES  # noqa: E402
from shared.metadata import default_metadata  # noqa: E402
from shared.utilities import TimeBase  # noqa: E402

PROTOCOL_VERSION = 'v1 (2026-11-14): idle, single-coil duty steps in 4 directions, duty ramp'
DIRS = {0.0: 'xplus', 90.0: 'yplus', 180.0: 'xminus', 270.0: 'yminus'}


def log_line(path, text):
    line = f'[{datetime.now(timezone.utc).isoformat(timespec="seconds")}] {text}'
    print(line, flush=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


class Protocol:
    def __init__(self, a):
        self.a = a
        self.kind = 'hardware' if a.hardware else 'sim'
        self.W, self.H = C.FRAME_SIZE
        ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        root = a.experiments_dir or os.path.join(ROOT, 'Experiments')
        self.run_dir = os.path.join(root, f'{ts}_protocol_{a.particle_id}')
        os.makedirs(self.run_dir, exist_ok=True)
        self.logp = os.path.join(self.run_dir, 'protocol_log.txt')
        self.mgr = ExperimentManager(self.run_dir)
        self.cases = []
        self.speed_by_duty = {}          # duty -> max observed peak speed (px/s), for room prediction
        self._last_centred_duty = None
        self._centre_reachable = True
        self.last_direction = None
        C.DUTY_SLEW = float(a.duty_slew)              # PWM-mode slew for crisp steps (recorded in protocol.json)
        self.rt, self.plant = build_plant(self.kind, port=a.port, camera_index=a.camera_index, fps=60.0)
        self.rt.start()
        self.tb = TimeBase.start()
        w_px = float(C.FRAME_SIZE[0])
        self.pixel_size_um = (float(a.view_width_mm) * 1000.0 / w_px) if a.view_width_mm else None
        self.est = FieldEstimator(default_metadata().coil_config, method=C.FIELD_METHOD, pixel_size_um=self.pixel_size_um)
        if self.pixel_size_um:
            self.log(f'pixel size {self.pixel_size_um:.3f} um/px from operator-stated view width {a.view_width_mm} mm over {w_px:.0f} px')
        self.log(f'plant: {self.plant.description}; camera {self.plant.camera_info}')
        self.log(f'protocol {PROTOCOL_VERSION}; PINS {C.PINS}; DUTY_SLEW {C.DUTY_SLEW}; duties {a.duties}; pulse {a.pulse}s pre {a.pre}s post {a.post}s')

    def log(self, text):
        log_line(self.logp, text)

    # ---- runtime helpers ------------------------------------------------------------------------
    def send(self, kind, value=None):
        d = self.rt.submit(Command.make(kind, value, 'cli'))
        if not d.enabled:
            self.log(f'  command {kind} {value} rejected: {d.reason}')
        return d

    def pos(self, wait_s: float = 0.5):
        """Latest tracked position; waits up to wait_s for one, so a single missed frame does not read as 'no room'."""
        t0 = time.time()
        while True:
            s = self.rt.status()
            if s.pos_img is not None:
                return np.array(s.pos_img)
            if time.time() - t0 >= wait_s:
                return None
            time.sleep(0.03)

    def wait_still(self, timeout=8.0, speed=3.0, hold=0.8):
        t0, still = time.time(), None
        while time.time() - t0 < timeout:
            s = self.rt.status()
            v = math.hypot(*s.vel) if s.vel else 999
            if s.pos_img is not None and v < speed:
                still = still or time.time()
                if time.time() - still > hold:
                    return True
            else:
                still = None
            time.sleep(0.05)
        return False

    def predicted_speed(self, duty):
        """Peak speed expected at `duty` from what was measured so far (linear extrapolation from the highest measured duty)."""
        if not self.speed_by_duty:
            return None
        d0 = max(self.speed_by_duty)
        return self.speed_by_duty[d0] * (duty / d0) if d0 > 0 else None

    def required_room(self, duty):
        v = self.predicted_speed(duty)
        if v is None:
            return self.a.min_room
        return max(self.a.min_room, self.a.margin + 1.3 * v * self.a.pulse)

    def room(self, direction_deg, p=None):
        p = self.pos() if p is None else p
        if p is None:
            return 0.0
        x, y = p
        return {0.0: self.W - x, 180.0: x, 90.0: y, 270.0: self.H - y}[direction_deg] - self.a.margin

    # ---- locate ---------------------------------------------------------------------------------
    def locate(self):
        fb = self.plant.feedback
        t0 = time.time()
        while fb.frame_index < 5 and time.time() - t0 < 5:
            time.sleep(0.05)
        if self.a.roi:
            rect = tuple(self.a.roi)
        else:
            frame = fb.latest()[0]
            g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            _, m = cv2.threshold(g, self.a.thresh, 255, cv2.THRESH_BINARY_INV)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ok = []
            for c in cs:
                a = cv2.contourArea(c)
                x, y, w, h = cv2.boundingRect(c)
                if self.a.min_area <= a <= self.a.max_area and x > 5 and y > 5 and x + w < self.W - 5 and y + h < self.H - 5:
                    ok.append((a, (x, y, w, h)))
            if not ok:
                raise SystemExit('no particle-sized dark blob clear of the edges; use --roi / --thresh')
            a, (x, y, w, h) = max(ok)
            rect = (max(0, x - 15), max(0, y - 15), w + 30, h + 30)
            self.log(f'auto-selected blob area {a:.0f} px at {(x, y, w, h)}')
        if self.a.thresh_rel:
            # background = median grey of a band around the selection box (the whole-frame median is pulled down by
            # dark regions such as a meniscus or the dish wall)
            g = cv2.cvtColor(fb.latest()[0], cv2.COLOR_BGR2GRAY)
            x, y, w, h = rect
            pad = 40
            x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(self.W, x + w + pad), min(self.H, y + h + pad)
            band = np.ones((y1 - y0, x1 - x0), bool)
            band[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
            bg = float(np.median(g[y0:y1, x0:x1][band]))
            self.a.thresh = int(round(self.a.thresh_rel * bg))
            self.log(f'threshold {self.a.thresh} = {self.a.thresh_rel} x local background {bg:.0f} (--thresh-rel; follows exposure / lighting changes)')
        for attempt in range(4):                       # the first learning pass can fail on a drifting / tiny particle
            fb.select(rect, thresh=self.a.thresh)       # seed with the dark threshold, not Otsu (dark bands near the particle)
            t0 = time.time()
            while fb.state not in ('locked', 'failed') and time.time() - t0 < 10:
                time.sleep(0.05)
            if fb.state == 'locked':
                break
            self.log(f'tracker attempt {attempt + 1}: {fb.message}; retrying with a larger box')
            x, y, w, h = rect
            rect = (max(0, x - 10), max(0, y - 10), w + 20, h + 20)
            time.sleep(0.5)
        if fb.state != 'locked':
            raise SystemExit(f'tracker: {fb.message}')
        tr = fb.tracker
        self.particle = dict(R_px=float(tr.R), area_px2=float(tr.A_ref), circularity=float(tr.circ_ref), solidity=float(tr.sol_ref),
                             darkness=float(tr.robot_int), background=float(tr.bg), roi=list(rect))
        self.log(f'tracker locked: {self.particle}')

    # ---- one recorded case ------------------------------------------------------------------------
    def run_case(self, case: dict, action):
        """action(rec) performs the stimulus while recording; returns extra dict (aborted reason etc.)."""
        meta = default_metadata()
        meta.experiment_id = f"{self.a.particle_id}_{case['id']}"
        meta.sample_id = self.a.sample_id
        meta.particle_id = self.a.particle_id
        meta.particle_shape = self.a.shape
        meta.operator = self.a.operator
        meta.notes = f"protocol {PROTOCOL_VERSION}; case {json.dumps(case)}"
        for k, v in self.plant.camera_info.items():
            if hasattr(meta.camera, k):
                setattr(meta.camera, k, v)
        if self.pixel_size_um:
            meta.camera.pixel_size_um = self.pixel_size_um
            meta.notes += f"; pixel size {self.pixel_size_um:.3f} um/px from operator-stated field-of-view width {self.a.view_width_mm} mm (not a graticule calibration)"
        self.check_alive()
        d = self.mgr.create(meta)
        with open(os.path.join(d, 'protocol.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(protocol=PROTOCOL_VERSION, case=case, particle=self.particle, duty_slew=C.DUTY_SLEW, pins=C.PINS), f, indent=2)
        rec = Recorder(self.rt, self.plant.camera, self.rt.supervisor, self.tb, codec=self.a.codec,
                       container_fps=float(self.plant.camera_info.get('nominal_fps') or 30), field_estimator=self.est)
        rec.start(d, self.mgr)
        extra = {}
        try:
            extra = action(rec) or {}
        except Exception as e:
            self.send('estop')
            extra = dict(aborted=f'exception {type(e).__name__}: {e}')
        finally:
            self.send('stop')
            time.sleep(self.a.post)
            self.send('disarm')
            st = rec.stop()
        case_out = dict(case, dir=d, frames=st['frames'], dropped=st['dropped'], **extra)
        if st['frames'] == 0:
            case_out['aborted'] = (case_out.get('aborted') or '') + ' no frames recorded (camera stalled)'
        self.cases.append(case_out)
        if case.get('type') in ('step', 'ramp'):
            self.last_direction = case['direction_deg']
            try:
                m = self.analyse_case(case_out)
                case_out['metrics'] = m
                pk = m.get('peak_speed_px_s')
                if pk == pk and pk is not None:
                    key = case.get('duty', case.get('duty_max'))
                    self.speed_by_duty[key] = max(self.speed_by_duty.get(key, 0.0), float(pk))
            except Exception as e:
                self.log(f'  (metrics failed: {e})')
        self.log(f"case {case['id']}: {st['frames']} frames, {st['dropped']} dropped{', ABORTED: ' + extra['aborted'] if extra.get('aborted') else ''} -> {d}")
        return case_out

    def frames_alive(self, max_stall=2.0):
        """True if the camera delivered a frame within max_stall seconds (USB resets freeze the feed silently)."""
        fb = self.plant.feedback
        idx = fb.frame_index
        t0 = time.time()
        while time.time() - t0 < max_stall:
            if fb.frame_index != idx:
                return True
            time.sleep(0.05)
        return False

    def check_alive(self):
        if not self.frames_alive():
            self.send('estop')
            raise RuntimeError('camera stalled: no frames for 2 s (USB reset / disconnect?)')

    def watchdog(self, seconds):
        t0, lost_since = time.time(), None
        fb = self.plant.feedback
        last_idx, last_t = fb.frame_index, time.time()
        while time.time() - t0 < seconds:
            if fb.frame_index != last_idx:
                last_idx, last_t = fb.frame_index, time.time()
            elif time.time() - last_t > 2.0:
                self.send('estop')
                raise RuntimeError('camera stalled during a pulse: coils cut (USB reset / disconnect?)')
            s = self.rt.status()
            if not s.robot_visible:
                lost_since = lost_since or time.time()
                if time.time() - lost_since > 0.3:
                    self.send('stop')
                    return 'robot lost'
            else:
                lost_since = None
                x, y = s.pos_img
                m = self.a.margin
                if x < m or x > self.W - m or y < m or y > self.H - m:
                    self.send('stop')
                    return f'near edge at ({x:.0f},{y:.0f})'
            time.sleep(0.02)
        return None

    # ---- losing and re-finding the particle ---------------------------------------------------------
    def visible(self, seconds=0.5):
        t0 = time.time()
        while time.time() - t0 < seconds:
            if self.rt.status().robot_visible:
                return True
            time.sleep(0.05)
        return False

    def dark_blobs(self, frame):
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        _, m = cv2.threshold(g, self.a.thresh, 255, cv2.THRESH_BINARY_INV)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in cs:
            a = cv2.contourArea(c)
            x, y, w, h = cv2.boundingRect(c)
            if self.a.min_area <= a <= self.a.max_area and x > 5 and y > 5 and x + w < self.W - 5 and y + h < self.H - 5:
                out.append((a, (x, y, w, h)))
        return out

    def ensure_tracked(self):
        """True if the particle is tracked; otherwise try to re-select it in the frame, then (optionally) pull it back with the
        coil opposite to the last push while watching the camera.  Nothing is recorded during recovery."""
        if self.visible(0.5):
            return True
        self.log('particle not tracked: trying to re-select it in the current frame')
        fb = self.plant.feedback
        frame = fb.latest()[0]
        if frame is not None and self.dark_blobs(frame):
            self.locate()
            if self.visible(1.0):
                return True
        if not self.a.recover or self.last_direction is None:
            return False
        back = (self.last_direction + 180.0) % 360.0
        for duty in (0.1, 0.2, 0.3):
            self.log(f'recovery: pulling toward {back:.0f} deg at duty {duty} while watching for the particle')
            self.send('set_mode', 'pwm'); self.send('set_duty_limit', 1.0); self.send('set_direction', back); self.send('arm')
            self.send('set_duty', duty)
            t0, seen = time.time(), False
            while time.time() - t0 < 3.0:
                frame = fb.latest()[0]
                if frame is not None and self.dark_blobs(frame):
                    seen = True
                    break
                time.sleep(0.05)
            self.send('stop'); self.send('disarm')
            if seen:
                time.sleep(1.0)
                try:
                    self.locate()
                except SystemExit:
                    continue
                if self.visible(1.0):
                    self.log('recovery succeeded')
                    return True
            time.sleep(1.0)
        self.log('recovery failed: particle not found')
        return False

    # ---- centring (standard starting position: equal distance to the coils) ----------------------------
    def centre(self):
        """Short pulses toward the frame centre until within --centre-tol px (or 25 pulses / 60 s).  Not recorded.
        Reports the final offset; keeps the same low duty for every particle so the step is itself standard."""
        cx, cy = self.W / 2, self.H / 2
        t0 = time.time()
        n = 0
        duty = float(self.a.centre_duty)
        no_progress = 0
        self.send('set_mode', 'pwm'); self.send('set_duty_limit', 1.0)
        start = self.pos()
        while n < 12 and time.time() - t0 < 40:
            self.check_alive()
            if n == 6 and start is not None and self.pos() is not None and math.hypot(*(self.pos() - start)) < 25:
                self.log('centring: no net progress after 6 nudges (meniscus pulls the particle back); giving up, cases run from the rest position')
                return False
            if not self.ensure_tracked():
                self.log('centring: particle lost')
                return False
            self.wait_still(timeout=4.0)
            p = self.pos()
            if p is None:
                continue
            dx, dy = cx - p[0], -(cy - p[1])                         # control frame (y up)
            if math.hypot(dx, dy) <= self.a.centre_tol:
                self.log(f'centred: particle at ({p[0]:.0f}, {p[1]:.0f}), {math.hypot(dx, dy):.0f} px from centre after {n} nudges')
                return True
            direction = (0.0 if dx > 0 else 180.0) if abs(dx) >= abs(dy) else (90.0 if dy > 0 else 270.0)
            dist = max(abs(dx), abs(dy))
            v = self.speed_by_duty.get(duty) or self.predicted_speed(duty) or 40.0
            seconds = float(np.clip(0.6 * dist / max(v, 10.0), 0.15, 1.5))
            self.send('set_direction', direction); self.send('arm'); self.send('set_duty', duty)
            ab = self.watchdog(seconds)
            self.send('stop'); self.send('disarm')
            n += 1
            p1 = self.pos()
            moved = math.hypot(*(p1 - p)) if (p1 is not None and p is not None) else 0.0
            if p1 is not None and p is not None:
                vmeas = moved / max(seconds, 1e-3)
                self.speed_by_duty[duty] = max(self.speed_by_duty.get(duty, 0.0), vmeas)
            self.log(f'centring nudge {n}: {direction:.0f} deg, duty {duty:.3f}, {seconds:.2f} s -> moved {moved:.0f} px{"  ABORT " + ab if ab else ""}')
            if moved < 0.08 * dist and moved < 15:                 # too weak at this duty: step up (bounded), give up if frozen
                no_progress += 1
                if moved < 1.0 and no_progress >= 3:
                    self.log('centring: no motion at all in 3 nudges (particle stuck or feed frozen); stopping centring')
                    break
                duty = min(duty * 1.5, 0.2)
            else:
                no_progress = 0
            if ab:
                time.sleep(1.0)
        p = self.pos()
        self.log(f'centring stopped after {n} nudges; particle at {None if p is None else tuple(p.round(0))}')
        return p is not None

    # ---- cases --------------------------------------------------------------------------------------
    def case_idle(self):
        def action(rec):
            rec.note('idle: coils off, tracker running')
            time.sleep(self.a.idle)
        self.run_case(dict(id='idle', type='idle', seconds=self.a.idle), action)

    def case_step(self, direction, duty, rep):
        cid = f'step_d{int(direction):03d}_u{duty:.2f}_r{rep}'

        def action(rec):
            self.send('set_mode', 'pwm'); self.send('set_duty_limit', 1.0); self.send('set_direction', direction); self.send('arm')
            p0 = self.pos()
            time.sleep(self.a.pre)
            rec.note(f'pulse on: direction {direction} deg ({DIRS[direction]}), duty {duty}')
            self.send('set_duty', duty)
            ab = self.watchdog(self.a.pulse)
            self.send('stop')
            rec.note('pulse off')
            return dict(aborted=ab, start=None if p0 is None else [float(p0[0]), float(p0[1])])
        return self.run_case(dict(id=cid, type='step', direction_deg=direction, coil=DIRS[direction], duty=duty, rep=rep,
                                  pre_s=self.a.pre, pulse_s=self.a.pulse, post_s=self.a.post), action)

    def case_ramp(self, direction):
        cid = f'ramp_d{int(direction):03d}_u{self.a.ramp_max:.2f}'

        def action(rec):
            self.send('set_mode', 'pwm'); self.send('set_duty_limit', 1.0); self.send('set_direction', direction); self.send('arm')
            time.sleep(self.a.pre)
            rec.note(f'ramp 0 -> {self.a.ramp_max} over {self.a.ramp_seconds} s toward {direction} deg')
            t0 = time.time()
            ab = None
            while time.time() - t0 < self.a.ramp_seconds:
                u = self.a.ramp_max * (time.time() - t0) / self.a.ramp_seconds
                self.send('set_duty', round(u, 4))
                ab = self.watchdog(0.05)
                if ab:
                    break
            self.send('stop')
            return dict(aborted=ab)
        return self.run_case(dict(id=cid, type='ramp', direction_deg=direction, coil=DIRS[direction], duty_max=self.a.ramp_max,
                                  ramp_s=self.a.ramp_seconds, pre_s=self.a.pre, post_s=self.a.post), action)

    def steps(self):
        pending = [(duty, d, r) for r in range(1, self.a.reps + 1) for duty in self.a.duties for d in (0.0, 180.0, 90.0, 270.0)]
        skipped = []
        while pending:
            if not self.ensure_tracked():
                self.log('particle lost and not recovered: remaining step cases skipped')
                skipped += [(it, 'particle lost') for it in pending]
                break
            self.wait_still()
            duty = pending[0][0]
            if self.a.centre and self._last_centred_duty != duty and self._centre_reachable:
                self._centre_reachable = self.centre()      # re-centre once per duty level, only while the centre is reachable
                self._last_centred_duty = duty
            v = self.predicted_speed(duty)
            if v is not None and v > self.a.max_speed:
                self.log(f'duty {duty}: predicted peak speed {v:.0f} px/s exceeds --max-speed {self.a.max_speed:.0f}; skipping this duty')
                skipped += [(it, f'predicted {v:.0f} px/s too fast') for it in pending if it[0] == duty]
                pending = [it for it in pending if it[0] != duty]
                continue
            # pick the pending case at this duty whose direction has the most room
            best, best_room = None, -1
            for item in pending:
                if item[0] != duty:
                    break
                rm = self.room(item[1])
                if rm > best_room:
                    best, best_room = item, rm
            need = self.required_room(duty)
            if best_room < need:
                # skip only this repetition's remaining cases at this duty; later repetitions of the same duty are
                # scheduled again (the particle may have moved back by then)
                rep = pending[0][2]
                group = [it for it in pending if it[0] == duty and it[2] == rep]
                self.log(f'no direction with >= {need:.0f} px of room for duty {duty} rep {rep} (best {best_room:.0f}); '
                         f'skipping {len(group)} case(s) of this repetition')
                skipped += [(it, 'no room') for it in group]
                pending = [it for it in pending if it not in group]
                continue
            pending.remove(best)
            self.case_step(best[1], duty, best[2])
        for (duty, d, r), why in skipped:
            self.cases.append(dict(id=f'step_d{int(d):03d}_u{duty:.2f}_r{r}', type='step', direction_deg=d, duty=duty, rep=r, skipped=why))

    # ---- analysis of the recorded cases ---------------------------------------------------------------
    @staticmethod
    def analyse_case(c):
        if 'dir' not in c:
            return {}
        rows = list(csv.DictReader(open(os.path.join(c['dir'], FILES['control']))))
        fl = lambda v: float(v) if v not in ('', None) else float('nan')
        t = np.array([fl(r['t_mono']) for r in rows]); x = np.array([fl(r['x_px']) for r in rows]); y = np.array([fl(r['y_px']) for r in rows])
        u = np.array([fl(r['pwm_mag']) for r in rows])
        out = dict(ticks=len(rows), lost_ticks=int(np.isnan(x).sum()))
        if c['type'] == 'idle':
            out.update(drift_px=float(np.hypot(np.nanmean(x[-10:]) - np.nanmean(x[:10]), np.nanmean(y[-10:]) - np.nanmean(y[:10]))) if len(x) > 20 else float('nan'),
                       jitter_px=float(np.nanstd(x) + np.nanstd(y)) / 2 if len(x) else float('nan'))
            return out
        on = u > 1e-6
        if not on.any():
            out['note'] = 'never energised'
            return out
        i0, i1 = int(np.argmax(on)), len(on) - 1 - int(np.argmax(on[::-1]))
        d = np.radians(c['direction_deg']); e = np.array([math.cos(d), math.sin(d)])
        pc = np.c_[x, -y]
        s_along = pc @ e
        v = np.gradient(s_along, t) if len(t) > 2 else np.zeros_like(t)
        v = np.convolve(np.nan_to_num(v), np.ones(3) / 3, 'same')
        seg = slice(i0, i1 + 1)
        valid = ~np.isnan(s_along[seg])
        if valid.sum() >= 2:
            sa = s_along[seg][valid]
            out['disp_along_px'] = float(sa[-1] - sa[0])
            pv = pc[seg][valid]
            out['disp_perp_px'] = float(np.hypot(*(pv[-1] - pv[0])) ** 2 - out['disp_along_px'] ** 2) ** 0.5 if np.hypot(*(pv[-1] - pv[0])) >= abs(out['disp_along_px']) else 0.0
        out['peak_speed_px_s'] = float(np.nanmax(v[seg])) if len(v[seg]) else float('nan')
        tail = v[seg][-max(3, int(0.5 / max(np.median(np.diff(t)), 1e-3))):]
        out['tail_speed_px_s'] = float(np.nanmean(tail)) if len(tail) else float('nan')
        mv = np.where(np.abs(v[seg]) > 8)[0]
        out['breakaway_s'] = float(t[i0 + mv[0]] - t[i0]) if len(mv) else None
        out['u_mean_on'] = float(np.nanmean(u[seg])); out['u_max'] = float(np.nanmax(u))
        if c['type'] == 'ramp':
            # (duty, speed) pairs with 0.15 s lag for a v(u) curve
            lag = int(round(0.15 / max(np.median(np.diff(t)), 1e-3)))
            pairs = [(float(u[k - lag]), float(v[k])) for k in range(i0 + lag, i1 + 1) if u[k - lag] > 0 and v[k] == v[k]]
            out['ramp_pairs'] = pairs
            if pairs:
                uu = np.array([p[0] for p in pairs]); vv = np.array([p[1] for p in pairs])
                start = np.where(vv > 8)[0]
                out['breakaway_duty'] = float(uu[start[0]]) if len(start) else None
        # after-pulse drift back (meniscus): displacement along command in the post window
        post = s_along[i1 + 1:]
        pv = post[~np.isnan(post)]
        out['post_drift_along_px'] = float(pv[-1] - pv[0]) if len(pv) > 2 else float('nan')
        return out

    def summarise(self):
        rows = []
        for c in self.cases:
            m = c.get('metrics') or (self.analyse_case(c) if 'dir' in c else {})
            rows.append({**{k: v for k, v in c.items() if k not in ('ramp_pairs',)}, **{k: v for k, v in m.items() if k != 'ramp_pairs'}})
            c['metrics'] = m
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(self.run_dir, 'protocol_summary.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: ('' if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})
        # duty -> speed fit per direction (steps) and global law fit
        fits = {}
        pts = [(c['duty'], c['metrics'].get('tail_speed_px_s'), c['direction_deg']) for c in self.cases
               if c.get('type') == 'step' and c.get('metrics') and not c.get('aborted')
               and isinstance(c['metrics'].get('tail_speed_px_s'), float) and c['metrics']['tail_speed_px_s'] == c['metrics']['tail_speed_px_s']]
        if pts:
            U = np.array([p[0] for p in pts]); V = np.array([p[1] for p in pts]); D = np.array([p[2] for p in pts])
            def r2(pred): return float(1 - np.sum((V - pred) ** 2) / max(np.sum((V - V.mean()) ** 2), 1e-12))
            k1 = float(np.sum(U * V) / max(np.sum(U * U), 1e-12)); k2 = float(np.sum(U ** 2 * V) / max(np.sum(U ** 4), 1e-12))
            fits['all'] = dict(n=len(pts), linear=dict(K=k1, R2=r2(k1 * U)), square=dict(K=k2, R2=r2(k2 * U ** 2)))
            for dd in sorted(set(D.tolist())):
                m = D == dd
                if m.sum() >= 2:
                    fits[f'dir_{int(dd)}'] = dict(n=int(m.sum()), linear_K=float(np.sum(U[m] * V[m]) / max(np.sum(U[m] ** 2), 1e-12)),
                                                   square_K=float(np.sum(U[m] ** 2 * V[m]) / max(np.sum(U[m] ** 4), 1e-12)),
                                                   points=[(float(a), float(b)) for a, b in zip(U[m], V[m])])
            better = 'square' if fits['all']['square']['R2'] > fits['all']['linear']['R2'] else 'linear'
            fits['suggestion'] = dict(ACTUATOR_LAW=better, K_PLANT=round(fits['all'][better]['K'], 1),
                                      note='steady speed (last 0.5 s of the pulse) vs duty, single-coil pushes; re-check with more repetitions')
        summary = dict(protocol=PROTOCOL_VERSION, particle_id=self.a.particle_id, shape=self.a.shape, particle=self.particle, plant=self.plant.description,
                       camera=self.plant.camera_info, pins=C.PINS, args=vars(self.a), cases=self.cases, fits=fits, run_dir=self.run_dir)
        with open(os.path.join(self.run_dir, 'protocol_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)
        return summary

    def close(self):
        try:
            self.send('estop')
        finally:
            try:
                self.rt.close()
            except Exception as e:                        # e.g. the Arduino disappeared mid-run: report, do not mask the summary
                self.log(f'WARNING: closing the runtime failed ({type(e).__name__}: {e}); if the Arduino lost USB the coils may still be '
                         f'energised with the last duty: power-cycle the supply / board')

    # ---- main sequence -----------------------------------------------------------------------------------
    def run(self):
        self.locate()
        if 'idle' in self.a.cases:
            self.case_idle()                       # before any coil has been energised: true baseline
        if self.a.centre:
            self._centre_reachable = self.centre()
        if 'steps' in self.a.cases:
            self.steps()
        if 'ramp' in self.a.cases and self.ensure_tracked():
            self.wait_still()
            v = self.predicted_speed(self.a.ramp_max)
            if v is not None and v > self.a.max_speed:
                self.a.ramp_max = max(min(self.speed_by_duty), self.a.max_speed / v * self.a.ramp_max)
                self.log(f'ramp maximum reduced to {self.a.ramp_max:.2f} to stay below --max-speed')
            best = max((0.0, 180.0, 90.0, 270.0), key=self.room)
            if self.room(best) >= self.required_room(self.a.ramp_max):
                self.case_ramp(best)
            else:
                self.log('ramp skipped: no room')
        return self.summarise()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--hardware', action='store_true')
    g.add_argument('--sim', action='store_true')
    ap.add_argument('--particle-id', required=True)
    ap.add_argument('--shape', choices=['spherical', 'ellipsoidal', 'irregular'], required=True)
    ap.add_argument('--sample-id', default='')
    ap.add_argument('--operator', default='')
    ap.add_argument('--duties', type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.5], help='ascending; higher duties are skipped automatically when the measured speed leaves no room')
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--pulse', type=float, default=1.0)
    ap.add_argument('--pre', type=float, default=0.5)
    ap.add_argument('--post', type=float, default=1.5)
    ap.add_argument('--idle', type=float, default=3.0)
    ap.add_argument('--ramp-max', type=float, default=0.8)
    ap.add_argument('--ramp-seconds', type=float, default=4.0)
    ap.add_argument('--cases', default='idle,steps,ramp')
    ap.add_argument('--duty-slew', type=float, default=5.0, help='PWM-mode slew (duty/s) used for the steps')
    ap.add_argument('--margin', type=int, default=40)
    ap.add_argument('--min-room', type=float, default=80.0)
    ap.add_argument('--thresh', type=int, default=60)
    ap.add_argument('--thresh-rel', type=float, default=None, help='seed threshold as a fraction of the frame median grey level (e.g. 0.70); overrides --thresh')
    ap.add_argument('--min-area', type=float, default=60.0)
    ap.add_argument('--max-area', type=float, default=6000.0)
    ap.add_argument('--roi', type=int, nargs=4, metavar=('X', 'Y', 'W', 'H'))
    ap.add_argument('--codec', choices=['ffv1', 'mjpg'], default='ffv1')
    ap.add_argument('--port', default=None)
    ap.add_argument('--camera-index', type=int, default=None)
    ap.add_argument('--view-width-mm', type=float, default=None, help='width of the camera field of view in mm (operator-stated); stored as camera.pixel_size_um')
    ap.add_argument('--experiments-dir', default=None)
    ap.add_argument('--recover', action='store_true', default=True, help='after a lost particle, pull with the opposite coil while watching the camera (default on)')
    ap.add_argument('--no-recover', dest='recover', action='store_false')
    ap.add_argument('--max-speed', type=float, default=220.0, help='px/s: cases whose predicted peak speed exceeds this are skipped (tracker and watchdog limit)')
    ap.add_argument('--centre', action='store_true', default=True, help='before the cases, nudge the particle to the frame centre with short low-duty pulses (default on)')
    ap.add_argument('--no-centre', dest='centre', action='store_false')
    ap.add_argument('--centre-duty', type=float, default=0.04, help='duty of the centring nudges')
    ap.add_argument('--centre-tol', type=float, default=60.0, help='px: stop centring when within this distance of the frame centre')
    ap.add_argument('--yes', action='store_true')
    a = ap.parse_args(argv)
    a.cases = [c.strip() for c in a.cases.split(',') if c.strip()]
    if a.hardware and not a.yes:
        print(f'This energises the coils on {C.ARDUINO_PORT} up to duty {max(max(a.duties), a.ramp_max)}. Type yes: ', end='')
        if input().strip().lower() != 'yes':
            return 1
    p = Protocol(a)
    s = None
    try:
        s = p.run()
    except Exception as e:
        p.log(f'run aborted: {type(e).__name__}: {e}')
        try:
            s = p.summarise()
        except Exception as e2:
            p.log(f'summary failed: {e2}')
    finally:
        p.close()
    if s is None:
        return 1
    print('\n=== protocol summary ===')
    for c in s['cases']:
        m = c.get('metrics', {})
        if c.get('skipped'):
            print(f"  {c['id']:28s} skipped ({c['skipped']})")
        elif c['type'] == 'idle':
            print(f"  {c['id']:28s} jitter {m.get('jitter_px', float('nan')):.2f} px  drift {m.get('drift_px', float('nan')):.1f} px  lost {m.get('lost_ticks')}")
        else:
            print(f"  {c['id']:28s} disp {m.get('disp_along_px', float('nan')):6.1f} px  tail {m.get('tail_speed_px_s', float('nan')):6.1f} px/s  "
                  f"peak {m.get('peak_speed_px_s', float('nan')):6.1f}  breakaway {m.get('breakaway_s')}  post-drift {m.get('post_drift_along_px', float('nan')):6.1f} px"
                  f"{'  ABORTED ' + str(c.get('aborted')) if c.get('aborted') else ''}")
    if s['fits']:
        print('  fits:', json.dumps(s['fits'].get('all')), '\n  suggestion:', s['fits'].get('suggestion'))
    print('run dir:', s['run_dir'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
