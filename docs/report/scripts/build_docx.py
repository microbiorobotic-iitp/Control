"""Build docs/report/Microrobot_Platform_Progress_Report.docx (python-docx)."""
import os
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = '/home/lochan/btp/biobr/Control'
FIG = os.path.join(ROOT, 'docs/report/figures')
OUT = os.path.join(ROOT, 'docs/report/Microrobot_Platform_Progress_Report.docx')
ACCENT = RGBColor(0x1F, 0x4E, 0x9A)
GREYTXT = RGBColor(0x55, 0x5B, 0x63)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ('left_margin', 'right_margin'):
    setattr(sec, side, Cm(2.2))
sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
TEXT_W = 21.0 - 4.4

st = doc.styles
st['Normal'].font.name = 'Calibri'
st['Normal'].font.size = Pt(11)
st['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'), 'Calibri')
st['Normal'].paragraph_format.space_after = Pt(6)
st['Normal'].paragraph_format.line_spacing = 1.12
for name, size, before, after in (('Heading 1', 17, 18, 8), ('Heading 2', 13.5, 14, 5), ('Heading 3', 11.5, 10, 4)):
    s = st[name]
    s.font.name = 'Calibri'; s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = ACCENT
    s.element.rPr.rFonts.set(qn('w:asciiTheme'), '') if False else None
    rf = s.element.rPr.rFonts
    for a in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        rf.set(qn(a), 'Calibri')
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    pf = s.paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True

# footer page number
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
def _field(par, code):
    r = par.add_run()
    for tag, txt in (('begin', None), (None, code), ('end', None)):
        if tag:
            e = OxmlElement('w:fldChar'); e.set(qn('w:fldCharType'), tag); r._r.append(e)
        else:
            e = OxmlElement('w:instrText'); e.set(qn('xml:space'), 'preserve'); e.text = txt; r._r.append(e)
    r.font.size = Pt(9); r.font.color.rgb = GREYTXT
fr = fp.add_run('Magnetic microrobot control and evaluation platform  |  page '); fr.font.size = Pt(9); fr.font.color.rgb = GREYTXT
_field(fp, 'PAGE')

FIGN = [0]
TABN = [0]


def H1(t): doc.add_heading(t, 1)
def H2(t): doc.add_heading(t, 2)
def H3(t): doc.add_heading(t, 3)


def P(text, bold_lead=None, italic=False, size=None, color=None, align=None):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead); r.bold = True
    _rich(p, text, italic=italic, size=size, color=color)
    if align:
        p.alignment = align
    return p


def _rich(p, text, italic=False, size=None, color=None):
    """**bold** and `code` inline markup."""
    import re
    for part in re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', text):
        if not part:
            continue
        if part.startswith('**'):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith('`'):
            r = p.add_run(part[1:-1]); r.font.name = 'Consolas'; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x8B, 0x1E, 0x3F)
        else:
            r = p.add_run(part)
        if italic:
            r.italic = True
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color


def B(items, style='List Bullet'):
    for it in items:
        p = doc.add_paragraph(style=style)
        p.paragraph_format.space_after = Pt(3)
        if isinstance(it, tuple):
            r = p.add_run(it[0]); r.bold = True
            _rich(p, it[1])
        else:
            _rich(p, it)


def N(items):
    B(items, 'List Number')


def _shade(cell, hexcol):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), hexcol)
    tcPr.append(sh)


def T(header, rows, widths=None, caption=None, size=9.5):
    if caption:
        TABN[0] += 1
        cp = doc.add_paragraph()
        r = cp.add_run(f'Table {TABN[0]}. '); r.bold = True; r.font.size = Pt(9.5)
        _rich(cp, caption, size=9.5)
        cp.paragraph_format.keep_with_next = True
        cp.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ''
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size); r.font.color.rgb = RGBColor(255, 255, 255)
        _shade(c, '1F4E9A')
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ''
            p = cells[i].paragraphs[0]
            _rich(p, str(v), size=size)
            p.paragraph_format.space_after = Pt(0)
            if k % 2 == 1:
                _shade(cells[i], 'EEF2F8')
    widths = widths or [1] * len(header)
    tot = sum(widths)
    t.autofit = False
    tblPr = t._tbl.tblPr
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
    for i, w in enumerate(widths):
        t.columns[i].width = Cm(TEXT_W * w / tot)
        for c in t.columns[i].cells:
            c.width = Cm(TEXT_W * w / tot)
    # repeat header row
    trPr = t.rows[0]._tr.get_or_add_trPr(); e = OxmlElement('w:tblHeader'); e.set(qn('w:val'), 'true'); trPr.append(e)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def F(name, caption, width=TEXT_W):
    path = os.path.join(FIG, name)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width))
    FIGN[0] += 1
    cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cp.add_run(f'Figure {FIGN[0]}. '); r.bold = True; r.font.size = Pt(9.5)
    _rich(cp, caption, size=9.5, color=GREYTXT)
    cp.paragraph_format.space_after = Pt(10)


def CODE(lines):
    for i, ln in enumerate(lines):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0) if i < len(lines) - 1 else Pt(8)
        p.paragraph_format.left_indent = Cm(0.4)
        pPr = p._p.get_or_add_pPr(); sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:fill'), 'F3F4F6'); pPr.append(sh)
        r = p.add_run(ln if ln else ' '); r.font.name = 'Consolas'; r.font.size = Pt(9)


def NOTE(text, label='Note. '):
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr(); sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:fill'), 'FFF4E0'); pPr.append(sh)
    p.paragraph_format.left_indent = Cm(0.3); p.paragraph_format.right_indent = Cm(0.3)
    r = p.add_run(label); r.bold = True
    _rich(p, text)


def BREAK():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# =====================================================================================================
# Title page
# =====================================================================================================
for _ in range(5):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('Magnetic Microrobot Control and\nOffline Evaluation Platform'); r.bold = True; r.font.size = Pt(26); r.font.color.rgb = ACCENT
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('Progress report: teleoperation, research-based control, Experiment GUI, Evaluation GUI and the first standard particle experiments')
r.font.size = Pt(13); r.font.color.rgb = GREYTXT
doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('Repository: microbiorobotic-iitp/Control, branch feature/teleop-control (commits 87acd36, 6cc6881)\n'
              'Work period: 29 October to 14 November 2026      Report date: 3 December 2026')
r.font.size = Pt(10.5)
doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('Status: phases 1 to 8 of 9 complete. Phase 9 (end-to-end runs on real datasets) is scheduled for the next bench session.')
r.italic = True; r.font.size = Pt(10.5)
for _ in range(8):
    doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('Every number in this report comes from a recorded log, a recorded dataset or the test suite. '
              'Simulator results are marked as such. Magnetic field and coil current values are model estimates, not measurements.')
r.font.size = Pt(9); r.font.color.rgb = GREYTXT

BREAK()
H1('Contents')
for line in ['1  Summary', '2  Hardware setup', '3  Software architecture of the control stack', '4  Teleoperation: Xbox controller, keyboard and CLI',
             '5  Safety design', '6  Plant identification and the improved velocity controller', '7  The two-application platform',
             '8  Experiment GUI', '9  Synchronised recording and the standard dataset', '10  Electrical and magnetic-field estimates; dataset validation',
             '11  Evaluation GUI', '12  Standard particle characterisation protocol', '13  Experiment campaign on the iron particle FE1',
             '14  Software verification', '15  Limitations and what is not yet verified', '16  Next steps (phase 9)', '17  References',
             'Appendix A  How to run everything', 'Appendix B  Repository layout']:
    pp = doc.add_paragraph(line); pp.paragraph_format.space_after = Pt(2)
BREAK()

# =====================================================================================================
H1('1  Summary')
P('The existing coil-control code of the rig (four electromagnets around a dish, an Arduino driving the coils, a USB microscope '
  'tracking the particle) was extended into a complete experimental platform. The work had two parts.')
B([('Control stack (first part). ', 'One command pipeline now serves an Xbox controller, the keyboard, a command line and a GUI. '
    'Direction and speed are separate setpoints. Every command passes a safety supervisor. Three drive modes are available: open-loop duty, '
    'closed-loop velocity and direct per-coil duty. Four controllers from the supplied papers were implemented. A new PID tuned from measured '
    'plant data (`pid2`) cut the velocity-tracking error on the real rig by 55 % compared with the legacy PID.'),
   ('Experiment and evaluation platform (second part, phases 1 to 8). ', 'The **Experiment GUI** runs the rig live: live microscope view and tracker, '
    'control panels, experiment metadata and synchronised lossless recording. The **Evaluation GUI** works offline on the recorded datasets: '
    'integrity check, pixel calibration, offline tracking, kinematics, particle geometry, correlation with estimated field and current, '
    'cross-experiment comparison and report export. Both applications share one dataset format.'),
   ('Standard test protocol. ', 'A scripted protocol (`protocol.py`) characterises any particle the same way: idle baseline, single-coil duty steps '
    'and a duty ramp, each case saved as a standard experiment. It was run on an iron particle (FE1) and produced 14 valid experiments '
    '(364 MB, 0 frames lost), which were analysed end to end in the Evaluation GUI.')])

T(['Area', 'Result', 'Evidence'], [
    ['Velocity control on hardware', '`pid2` RMSE 12.1 px/s vs 26.9 px/s for the legacy PID (40 px/s step, 6 runs each); settles in 0.3 s', 'logs/hwtest/step_*.csv, Section 6'],
    ['Plant identification', 'Grey particle: v = 870 u^2 (induced moment); iron fragment: about 1900 u (linear), 0.3 s stick', 'logs/hwtest/sweep_*.csv, drive_test_*.csv'],
    ['Recording', 'FFV1 lossless video plus 6 CSV streams; every control row aligned to the frame it used (0.00 ms offset by construction)', 'Section 9, tests'],
    ['FE1 campaign', '12 steps + idle + ramp, all valid; per-coil gain +X about 250, -Y about 120, -X about 6 px/s per unit duty; breakaway duty 0.033', 'Experiments/20261114_114637_protocol_FE1'],
    ['Software tests', '187 automated tests pass (simulator, GUI offscreen, recording, validation, analysis)', '`python -m pytest`'],
    ['Code size', 'about 16 600 lines of Python in the repository (existing and new)', 'git ls-files'],
], widths=[3.2, 8.5, 4.5], caption='Main results at a glance.')

H2('What has and has not been verified on hardware')
T(['Verified on the real rig', 'Software only (simulator, webcam or offline)'], [
    ['Arduino Firmata link, pin-to-coil map (pulse test), microscope capture by name', 'Magnetic-field and coil-current values (model estimates, no probe or current sensor yet)'],
    ['Open-loop pulses with video (iron fragment, grey particle, FE1)', 'Pixel-to-micrometre scale (no calibration target photographed yet)'],
    ['Closed-loop velocity steps for all controllers (grey particle)', 'COMSOL field-map import (tested on a synthetic export)'],
    ['Joystick and GUI driving with live feed', 'Velocity mode on FE1 (K_PLANT not re-identified for this particle)'],
    ['Full protocol run with recording, validation and offline analysis (FE1)', '+Y coil response on FE1 (skipped: no room at the rest position)'],
], widths=[8, 8], caption='Scope of verification.')

# =====================================================================================================
H1('2  Hardware setup')
P('The rig has four electromagnets (+X, -X, +Y, -Y) around a liquid-filled dish holding the particle, a four-channel coil driver fed by a DC '
  'bench supply, an Arduino Uno R3 running StandardFirmata 2.5, and a USB microscope looking down on the dish. The Python stack on a Linux '
  'laptop talks to the Arduino over USB serial (pyfirmata2) and reads the microscope through V4L2.')
F('wiring.png', 'Connections of the rig. Each driver channel takes one PWM pin (duty) and one direction pin from the Arduino.', width=11)

H2('2.1  Pin map (re-wired and re-checked on 14 November 2026)')
P('After the hardware was re-wired, each channel was pulsed alone with `pinmap.py` while a particle was tracked, and the observed push direction '
  'was compared with the configured coil. Two channels were found swapped and `config.PINS` was rewritten.')
T(['Coil', 'PWM pin', 'DIR pin', 'How it was verified'], [
    ['+X', 'D3', 'D2', 'pinmap pulse: 12 px toward +X (7 deg off axis)'],
    ['-X', 'D10', 'D12', 'pinmap pulse: 13 px toward -X (3 deg off axis); was configured as -Y before'],
    ['+Y', 'D9', 'D13', 'pinmap pulse: 10 px toward +Y (19 deg off axis)'],
    ['-Y', 'D11', 'D7', 'no motion with the weak grey particle; the iron particle FE1 later moved strongly toward -Y on this channel'],
], widths=[1.5, 1.8, 1.8, 11], caption='Coil pin assignment in `config.PINS`.')
P('Arduino PWM runs at the Firmata default of about 490 Hz, so only PWM-capable pins can drive coils. The microscope is found by its V4L2 name '
  '("USB 2.0 Camera") because its index changes each time it is re-plugged. The serial port falls back to the only /dev/ttyACM* or /dev/ttyUSB* present.')

H2('2.2  Microscope view and the particle used in the campaign')
F('fe1_view.png', 'Raw lossless frame from the FE1 idle experiment. The particle rests near the top of the frame, next to the dark meniscus band. '
  'Coil sides are taken from the measured push directions (the -Y coil moves the particle down the image).', width=13.5)
F('fe1_crop.png', 'Close-up of FE1: radius about 6.3 px, grey level 37 on a background of 117, circularity 0.89 (values the protocol stores in each `protocol.json`).', width=9)

H2('2.3  Bench issues found during testing')
B(['**USB resets.** The microscope re-enumerated about 68 times during one day (USB device number 68). In one protocol run the camera froze silently and '
   'the Arduino dropped with a serial I/O error. Fix in software: camera-stall detection that cuts the coils and stops the run. Fix on the bench (pending): '
   'separate root USB ports or a powered hub.',
   '**Meniscus.** The liquid surface pulls the particle back to a rest position near the top edge within seconds. This makes the response strongly '
   'position dependent and left no room for +Y steps.',
   '**Coil asymmetry at the rest position.** The -X coil barely moves FE1 (about 6 px/s per unit duty), while +X gives about 250. This is most likely '
   'distance (the particle sits far from the -X coil), but the -X channel current should be checked.',
   '**Pixel scale.** No calibration target has been photographed yet, so all lengths are in pixels.'])

# =====================================================================================================
H1('3  Software architecture of the control stack')
P('All inputs produce the same `Command` object, and every command takes the same path to the coils. This guarantees one set of safety rules '
  'whichever input device is used, and it lets the simulator, the GUI and the recorder see exactly what the hardware sees.')
F('pipeline.png', 'Command pipeline (package `microctl`). Red: safety. Blue: the control law selected by the drive mode.', width=12.5)
T(['Stage', 'Module', 'What it does'], [
    ['Sources', '`microctl/inputs/`, `experiment_gui/coil_controller/gui_source.py`', 'Xbox pad (pygame), keyboard (raw terminal or preview window), CLI, GUI. Each command carries its source, kind, value and creation time.'],
    ['Validation', '`microctl/commands.py`', 'Checks kind, value ranges and mode names. Modes: `pwm`, `velocity`, `coils`. Sources: cli, keyboard, xbox, gui, system.'],
    ['Safety', '`microctl/safety.py`', 'Arming, latched e-stop, active-source ownership, input watchdog, lost-robot and wall guards, duty cap. Logs every decision.'],
    ['Setpoints', '`microctl/setpoints.py`', 'Direction (deg), magnitude (duty or px/s) and mode held independently, so steering does not change speed and vice versa. Per-coil duties in coils mode.'],
    ['Shaper', '`microctl/runtime.py`', 'Rate-limits the setpoints (smooth steering, duty slew).'],
    ['Controller', '`microctl/controllers.py`', 'pwm: direct duty. velocity: `pid` (legacy), `pid2`, `adrc`, `adaptive`, `smc`. Estimators `ema`, `hgo`, `eso` in `microctl/estimators.py`.'],
    ['Actuator', '`microctl/runtime.py`', 'Square-law linearisation (controller output w, coil gets sqrt(w)), cap at MAX_PWM, duty slew, vector to four coil duties.'],
    ['Driver', '`microctl/plant.py`', 'Arduino Firmata driver, a null driver for dry runs, and a simulator (meniscus, breakaway, latency, square law).'],
], widths=[2.2, 5, 9], caption='Pipeline stages.')
P('The loop is paced by the camera (about 31 Hz on the microscope). Each control tick takes the timestamp of the frame it used, which is what makes '
  'frame-accurate alignment of video and control data possible later (Section 9).')

# =====================================================================================================
H1('4  Teleoperation: Xbox controller, keyboard and CLI')
P('Three interfaces were added in the first part and a fourth (the GUI) in phase 1. Only one source is active at a time. Switching source performs a safe stop. '
  'Direction and magnitude are always separate: the left stick or A/D steer, the stick deflection or W/S set the magnitude.')
H2('4.1  Xbox controller')
T(['Input', 'Action'], [
    ['Left stick up / down', 'magnitude forward / reverse, proportional to deflection times the mode limit; hold-to-move (release = stop)'],
    ['Left stick left / right', 'steer: rotates the direction at up to 90 deg/s'],
    ['Right stick (> 50 %)', 'point: direction = stick angle'],
    ['RT / LT', 'raise / lower the active limit slowly (0.1 of the hard maximum per second)'],
    ['LB / RB', 'direction +45 / -45 deg'],
    ['D-pad', 'fine magnitude and direction steps'],
    ['B', 'safe stop (magnitude 0, outputs off)'],
    ['Back', 'emergency stop, latched'],
    ['Start', 'arm / disarm'],
    ['A / X / Y', 'latch mode / cycle pwm-velocity / direction to 0 deg'],
], widths=[4, 12], caption='Gamepad mapping (`microctl/inputs/gamepad.py`).')
P('Stick processing: radial dead zone 0.15, expo curve 0.5, smoothing 0.35, 50 Hz polling. A disconnect sends stop and disarm at once. Independently, the '
  'runtime disarms when no gamepad heartbeat arrives for 0.5 s, which also catches a frozen poll thread.')
H2('4.2  Keyboard')
T(['Key', 'Action', 'Key', 'Action'], [
    ['W / S', 'magnitude up / down (below 0 = reverse)', 'A / D', 'direction counter-clockwise / clockwise'],
    ['Arrows', 'fine magnitude / direction', '+ / -', 'raise / lower the limit'],
    ['0 to 8', 'direction presets', 'Space', 'safe stop'],
    ['X', 'emergency stop (latched)', 'E', 'arm / disarm'],
    ['M', 'cycle mode', 'Esc', 'leave keyboard mode'],
], widths=[2, 6, 2, 6], caption='Keyboard mapping (terminal, camera preview window and Experiment GUI).')
H2('4.3  Command line')
P('`python drive.py` opens a `microctl>` prompt (simulator by default; `--hardware` for the coils). Commands include `arm`, `stop`, `estop`, `direction set 90`, '
  '`duty set 0.1`, `velocity set 40`, `mode velocity`, `limit up|down`, `control xbox|keyboard`, `config show` and `config set KEY VALUE` for live tuning, and `diagnostics`.')

# =====================================================================================================
H1('5  Safety design')
P('Existing hardware limits in `config.py` were not changed. The new layers sit in front of them.')
T(['Mechanism', 'Value / behaviour', 'Where'], [
    ['Arming', 'outputs stay off until an explicit arm (Start, E, `arm`, or the GUI ARM button); a hardware launch also asks for confirmation', 'safety.py, experiment_gui/main.py'],
    ['Emergency stop', 'stop and disarm, latched until the next stop command', 'safety.py'],
    ['Input watchdog', 'xbox 0.5 s, keyboard 1.0 s, GUI 2.0 s (GUI sends a heartbeat), CLI off', '`INPUT_TIMEOUT_S`'],
    ['Lost robot', 'coils cut after 0.3 s without a tracked robot', '`LOST_TIMEOUT`'],
    ['Wall guard', 'stop when the robot is within 40 px of the edge it moves toward', '`WALL_MARGIN_PX`, `WALL_GUARD`'],
    ['Duty limits', 'hard cap MAX_PWM = 1.0; adjustable working limit per mode; duty slew limit', '`MAX_PWM`, `TELEOP_DUTY_LIMIT`, `DUTY_SLEW`'],
    ['Source ownership', 'commands from a non-active source are rejected and logged with the reason', 'safety.py'],
    ['Shutdown', 'closing any application (or an exception) writes zero to every coil', 'runtime.close(), GUI closeEvent'],
    ['Protocol watchdog', 'particle lost for 0.3 s, near the edge, or camera stalled: coils off, case aborted', 'protocol.py'],
], widths=[3, 9, 4], caption='Safety layers.')

# =====================================================================================================
H1('6  Plant identification and the improved velocity controller')
P('The task was to improve the PID controller or suggest a better algorithm, and to show that it works better. The approach: measure the plant on '
  'the rig, tune a controller from that model, then compare every controller on the real hardware under the same conditions.')
H2('6.1  What was wrong with the legacy PID')
P('The legacy law computes a correction M in px/s and divides it by the plant gain (G = 900) before it reaches the coils. With KP = 2e-3 the effective '
  'gain is 2.2e-6 duty per px/s, so a 35 px/s error changes the duty by less than 0.0001. The controller is therefore open loop with a guessed gain. '
  'On the rig it applied duty 0.211 in every run and gave 79 px/s in one direction and 20 px/s in the other for the same 40 px/s setpoint.')
H2('6.2  Measured plant')
F('drive_test_frames.png', 'First drive on the real rig (29 Oct 2026): iron fragment, two 1 s pulses at duty 0.10, recorded with the microscope.')
T(['Object', 'Law', 'Gain', 'Dynamics', 'Source'], [
    ['Iron fragment', 'linear: v = K u', 'K about 1900 px/s per unit duty (180 to 200 px/s at 0.10)', '0.3 s stick before breakaway, about 0.1 s to 90 % speed; 60 to 80 px/s drift back after the pulse', 'logs/drive_test_*.csv'],
    ['Grey particle', 'square: v = K u^2', 'K = 870', 'time constant < 0.05 s, breakaway near duty 0.1, meniscus pull up to about 40 px/s', 'logs/hwtest/sweep_*.csv'],
], widths=[2.2, 2.4, 3.6, 5.2, 3], caption='Identified plant behaviour.')
F('grey_sweep.png', 'Open-loop sweep on the grey particle. The square law matches the expected physics: for an induced moment the force scales with '
  'the gradient of B squared, hence with current squared.', width=11)
H2('6.3  The new controller `pid2`')
P('`pid2` is a PID in actuator units, tuned with the SIMC rules (Skogestad 2003) from the identified first-order-plus-dead-time model '
  '(K = 870, tau = 0.05 s, dead time 0.07 s). Its parts:')
B(['**Static linearisation** of the square actuator law: the controller commands a virtual input w with v = K w, and the coil receives sqrt(w) (Khalil 2002, ch. 13).',
   '**Feedforward** u_ff = v_ref / K.',
   '**Back-calculation anti-windup** with tracking time Tt = 0.1 s (Astrom and Hagglund 2006, sec. 3.5), so the integrator does not wind up against the duty cap or slew limiter.',
   '**Derivative on the measurement** with a first-order filter (off by default, as SIMC gives none for a first-order model).'])
CODE(['w   = u_ff + Kc*e + I - D            e = v_ref - v_hat',
      'dI/dt = Kc/Ti * e + (w_applied - w)/Tt,   |I| <= 0.1',
      'Kc  = tau / (K * (tau_c + theta)),  tau_c = theta  ->  Kc = 4.1e-4 per px/s',
      'Ti  = 2*tau = 0.10 s,  Td = 0,  Tt = 0.1 s'])
P('The research controllers from the papers (ADRC with an extended state observer, Fan 2022; adaptive gain with a high-gain observer, Arcese 2013; RBF '
  'sliding-mode, Liu 2023) run on the same linearised input, and their nominal gain now comes from the measured plant.')
H2('6.4  Hardware comparison')
P('Protocol: `hwtest.py step`, 40 px/s step for 2 s, directions alternating between image-left (meniscus helps) and image-right (meniscus resists), '
  'robot started between x = 256 and 352 px, grey particle.')
F('controller_rmse.png', 'Whole-run RMSE of the speed on the rig. `pid2` with the EMA estimator is the best and most consistent configuration.', width=13)
F('controller_traces.png', 'Recorded velocity steps. The legacy PID overshoots to 2x the setpoint when the meniscus helps and stays low when it resists; '
  '`pid2` settles near 40 px/s in both directions.')
T(['Controller / estimator', 'Runs', 'RMSE mean [min..max] px/s', 'Settle', 'Last 0.5 s, dir 0 / 180 px/s'], [
    ['**pid2 / ema (default)**', '6', '**12.1** [9.5..14.4]', '0.30 s', '32 / 40'],
    ['pid2 / hgo', '2', '16.7 [12.2..21.2]', '0.24 s', '32 / 36'],
    ['smc / hgo (K 0.03)', '2', '18.8 [14.8..22.8]', '0.16 s', '20 / 36'],
    ['adrc / eso (omega 12)', '4', '19.7 [17.4..24.7]', '1.4 s', '24 / 33'],
    ['adaptive / hgo', '2', '26.0 [15.6..36.5]', '0.57 s', '28 / 73'],
    ['pid / ema (legacy)', '6', '26.9 [15.2..41.7]', 'never at setpoint', '24 / 67'],
], widths=[4.2, 1.3, 4, 2.6, 4], caption='Hardware results, 40 px/s velocity step (from docs/CONTROL_IMPROVEMENT.md).')
NOTE('`pid2` still has a steady shortfall of about 8 px/s toward image-right, where the meniscus load keeps growing. A calibration model would turn '
     'that load into feedforward; it was not run. The comparison covers one particle and one setpoint; the ranking is clear at this sample size, '
     'the exact numbers less so.')
BREAK()

# =====================================================================================================
H1('7  The two-application platform')
P('The second part followed a nine-phase brief: an **Experiment GUI** that runs and records experiments on the rig, and an offline **Evaluation GUI** '
  'that analyses them. The two never talk to each other directly; they share a dataset format. Raw recordings are never modified: analysis results go '
  'into an `analysis/` subfolder.')
F('platform.png', 'Data flow between the two applications. `protocol.py` uses the same pipeline and writes the same datasets.', width=16)
T(['Phase', 'Content', 'Status'], [
    ['1', 'Experiment GUI: live view, tracker selection, control / coils / experiment / status panels', 'done (hardware tested)'],
    ['2', 'Common time base and synchronised recording (video + CSV streams, pause / resume)', 'done (hardware tested)'],
    ['3', 'Electrical and magnetic-field estimates (bench table, coil model, COMSOL import)', 'done, software only'],
    ['4', 'Metadata, manifest with SHA-256 hashes, dataset validator', 'done'],
    ['5', 'Evaluation GUI shell: loading, video player, metadata, recording info, integrity', 'done'],
    ['6', 'Pixel calibration and offline particle tracking with geometry', 'done'],
    ['7', 'Motion (kinematics) and geometry-over-time analysis', 'done'],
    ['8', 'Correlation with estimates, cross-experiment comparison, export and reports', 'done'],
    ['9', 'End-to-end validation on real datasets at the bench', 'next bench session'],
], widths=[1.2, 11, 4], caption='Phases of the platform brief.')
BREAK()

# =====================================================================================================
H1('8  Experiment GUI')
P('Start: `python experiment_gui/main.py --hardware` (or `--sim`, `--camera-only`, `--dry-run`). The window has the live view on the left and four '
  'tabs plus a time-stamped log on the right. The screenshots below were taken in simulator mode so they can be reproduced without the rig; the '
  'hardware mode shows the same window with the microscope image.')
F('exp_gui_locked.png', 'Experiment GUI after the operator dragged a box around the particle: the tracker learns its size and darkness, then locks (green contour).')
F('exp_gui_driving.png', 'Driving in open-loop duty mode: direction 45 deg, duty 0.25. The yellow arrow is the commanded direction; the HUD shows run state, '
  'source, mode, setpoints, frame number and tracker state.')
H2('8.1  Live view and selection')
P('Drag a rubber-band box on the live view to start the tracker; "Deselect robot" clears it. The HUD overlay is drawn on the displayed image only. The '
  'recorded video stays raw.')
H2('8.2  Control tab')
F('exp_tab_control.png', 'Control tab.', width=11)
B([('Control source: ', 'GUI, keyboard, Xbox or CLI. Only the active source is obeyed.'),
   ('Arm / stop: ', 'ARMED indicator, Disarm, STOP (Space), E-STOP (X).'),
   ('Setpoints: ', 'mode (pwm / velocity / coils), direction dial with +X/+Y/-X/-Y presets, magnitude (negative = reverse) and the working limit. '
    'Direction and magnitude are independent.')])
H2('8.3  Coils tab')
F('exp_tab_coils.png', 'Coils tab: direct duty per coil (coils mode), with an all-off button.', width=11)
P('Used for pin checks and single-coil experiments. Each coil has a slider and a spin box. The per-coil cap and the safety supervisor still apply.')
H2('8.4  Experiment tab')
F('exp_tab_experiment.png', 'Experiment tab: metadata form, create / save / validate.', width=11)
P('The form records experiment id, sample id, particle id and shape class, operator, notes, the coil geometry (turns, radii, winding length, wire, resistance, rated current), core, pole-face-to-dish distance (default 10 mm), PWM settings and the supply limits and displayed readings. '
  '"New experiment" creates a timestamped folder with `experiment.json`, which also stores the coil configuration, PWM settings, safety limits, '
  'camera, software version (git commit) and a snapshot of `config.py`. "Validate dataset" runs the phase 4 validator.')
H2('8.5  Status tab')
F('exp_tab_status.png', 'Status tab: plant, loop rate, tracker state, controller status and the electrical / field ESTIMATE lines.', width=11)
H2('8.6  Record bar')
F('exp_record_bar.png', 'Record bar under the live view: Record, Pause, Resume, Stop and save, a note field and a DC-supply reading entry.', width=11)
P('Supply voltage and current are typed in from the supply display and saved as `supply_observation` events labelled "operator observation", never '
  'as measurements, because no current sensor is connected.')

# =====================================================================================================
H1('9  Synchronised recording and the standard dataset')
P('One time base per session: `t_mono` is `perf_counter` seconds since start, and `t0_utc` is the UTC time of t_mono = 0. Every row of every stream '
  'carries both. Camera frames are stamped in the grab thread. Each control tick takes the timestamp of the frame it used, so frames and ticks align '
  'exactly. Before this fix the ticks were stamped 32.7 ms early, and the validator now flags datasets with that flaw.')
P('Writers run in their own threads behind bounded queues. If the disk is slow, frames are dropped and counted, and the camera and control loop are '
  'never blocked. Pause and resume create numbered segments.')
T(['File', 'One row per', 'Content'], [
    ['experiment.json', 'experiment', 'metadata, coil configuration, limits, camera, software version, config snapshot, time base, recording summary, field model'],
    ['video.mkv', 'frame', 'raw frames, FFV1 lossless (MJPG fallback); no overlay'],
    ['frames.csv', 'frame', 'frame index, camera counter, segment, t_mono, t_utc'],
    ['control.csv', 'control tick', 'mode, armed, setpoints, tracked position and velocity, PWM vector, duty per coil, controller status'],
    ['inputs.csv', 'command', 'source, kind, value, accepted or rejected and the reason'],
    ['events.csv', 'event', 'supervisor events, record start / pause / stop, notes, supply observations'],
    ['electrical.csv', 'control tick', 'estimated coil currents (and voltage when a supply reading exists), labelled is_measured = 0'],
    ['field.csv', 'control tick', 'estimated B vector, |B|, gradient at the particle or dish centre, method, is_measured = 0'],
    ['recording_info.json', 'recording', 'codec, frames written / dropped, segments, durations'],
    ['manifest.json', 'experiment', 'size and SHA-256 of every file'],
    ['protocol.json', 'experiment', '(protocol runs) case parameters, particle size, pin map'],
], widths=[3.2, 2.4, 10.5], caption='Standard experiment folder.')
T(['Quantity (laptop webcam, 4 s with one pause)', 'Value'], [
    ['frames in video / rows in frames.csv', '119 / 119, 0 dropped'],
    ['frame interval', 'mean 33.7 ms, std 2.0 ms'],
    ['tick time minus grab time of its frame', '0.00 ms (was -32.7 ms before the fix)'],
    ['FFV1 encode time / size', 'about 6 ms per frame; about 9 MB/s'],
], widths=[9, 7], caption='Timing measured on real camera hardware (phase 2).')
P('On the microscope, the 14 FE1 experiments were recorded the same way with 0 frames lost.')

# =====================================================================================================
H1('10  Electrical and magnetic-field estimates; dataset validation')
P('No current sensor or field probe is connected, so these quantities are **estimated** and labelled as such in every row and in the metadata. '
  'The duty cycle is never used as a proxy for field. The chain is duty, then current (measured bench table), then field (model or scaled measurement).')
T(['Quantity', 'How it is estimated'], [
    ['Coil current', 'linear interpolation in the bench table `magnetic force analysis/exp.csv` (duty to current, with / without core). Two non-monotonic '
     'with-core entries (0.5 A at 0.05, 0.9 A at 0.10) are excluded and reported as anomalies.'],
    ['Coil voltage', 'only when the operator logged a supply reading: V_supply x duty'],
    ['Field B and gradient', '`coil_model`: thick-solenoid on-axis formula (bobbin 5 to 15 mm, 38 mm long, 790 turns), superposed over four coils, pole face '
     'to dish centre 10 mm; or `bench_table_scaled`: measured pole-face field (mT) scaled by the model fall-off; or `comsol`: imported field maps'],
    ['Evaluation point', 'the particle position when a pixel scale is known, otherwise the dish centre'],
], widths=[3.2, 13], caption='Estimation chain (`experiment_gui/magnetic_field/`).')
P('The validator (`shared/data_schema/validate.py`, also a GUI button and a CLI) checks the hashes in the manifest, that the video decodes with the same '
  'frame count as `frames.csv`, strictly increasing timestamps and counters, control rows never stamped before their frame, duties in [0, 1], a complete '
  'recorder lifecycle, and one-to-one alignment of the estimate streams with control rows. A tampered byte, a truncated file or a missing video are '
  'all detected (tests). All 14 FE1 experiments validate as OK.')
BREAK()

# =====================================================================================================
H1('11  Evaluation GUI')
P('Start: `python evaluation_gui/main.py --all Experiments/<run folder>`. The left panel lists the loaded experiments with their integrity state; '
  'the right side has eleven tabs. All screenshots in this section show real data: the FE1 run of 14 November with the +X step at duty 0.10 selected.')
H2('11.1  Video')
F('eval_video.png', 'Frame-accurate player: frame index, t_mono, UTC, segment, camera counter and the control state of that frame. The offline track is overlaid (red path, contour).')
H2('11.2  Calibration')
F('eval_calibration.png', 'Calibration tab: two points on a known length give micrometres per pixel with an uncertainty (0.5 px click error). '
  'Calibrations can be saved to the experiment or to a library for reuse with the same optics.')
P('Not yet used on real data because no calibration target has been photographed. Every analysis falls back to pixels and says so.')
H2('11.3  Tracking')
F('eval_tracking.png', 'Offline tracking: box on a frame, track forward, correct and re-track from any frame, coverage counts and per-frame geometry. '
  '93 of 93 frames tracked for this case.')
P('The offline tracker reuses the live `RobotTracker`. Per frame it stores centroid, area, perimeter, equivalent diameter, circularity, solidity, '
  'fitted ellipse axes and orientation, aspect ratio, eccentricity and Feret diameters, plus a status (full / partial / absent / manual) and a confidence.')
NOTE('While preparing this report, a 44 px selection box around FE1 failed on every frame because it took in the dark meniscus band next to the particle. '
     'A tight box (24 px) tracked 93 of 93 frames. For small dark particles near the meniscus, draw the box tightly. A threshold-seeded start (already used '
     'by the live tracker) should be added to the offline tracker.', 'Usage finding. ')
H2('11.4  Motion')
F('eval_motion.png', 'Motion tab: trajectory coloured by coil state, speed with the duty overlaid, acceleration and direction of motion against the command. '
  'Summary: 88 px path, mean speed 50.5 px/s while the coil is on, peak 110 px/s.')
P('Kinematics use `t_mono` (never the nominal frame rate); gaps longer than 3 median frame intervals break the differentiation. Positions come from the '
  'offline track when present, otherwise from the live tracker in `control.csv`.')
H2('11.5  Geometry')
F('eval_geometry.png', 'Geometry over time: area, equivalent diameter, circularity, aspect ratio and orientation, with coil-on periods shaded.')
H2('11.6  Correlation')
F('eval_correlation.png', 'Correlation tab on the ramp experiment: duty against particle speed, frame level, power-law fit y = 1183 u^1.43 '
  '(exponent 95 % CI 1.32 to 1.54, R^2 0.85, n 122). The curved residuals show that one power law does not capture the rise near the coil: '
  'the response depends on position as well as duty.')
P('Eight preset analyses (A to H): duty, estimated current, |B| and gradient against speed; field direction against motion direction (circular statistics); '
  'response per excitation episode; and a free x-y choice. Fits: linear, proportional, quadratic and power law with 95 % confidence intervals and residuals. '
  'Every fitted coefficient is reported as "empirical for these datasets, not a physical constant", and field axes are marked as estimates.')
H2('11.7  Comparison')
F('eval_comparison.png', 'Comparison across the 14 experiments: one row per experiment (or per pulse), grouped statistics with 95 % CI, and plots by group and series '
  '(here mean speed vs duty, one line per direction; the 0.091 point is the ramp case\'s mean duty).')
H2('11.8  Export, Recording, Metadata and Integrity')
F('eval_export.png', 'Export tab: motion / episode / fit CSVs, figures as PNG and SVG, and a Markdown experiment report, all written to `analysis/`.')
F('eval_integrity.png', 'Integrity tab: validator result (manifest hashes, frame counts, timestamps, alignment) for the selected experiment.')
P('The Recording tab shows `recording_info.json` (codec, lossless flag, frames, drops, segments). The Metadata tab shows `experiment.json` as a tree, '
  'including the config snapshot and the field-model assumptions.')

# =====================================================================================================
H1('12  Standard particle characterisation protocol')
P('Goal: every particle (the iron particle now, the group\'s own magnetic microparticles later) gets the same scripted, fully recorded set of tests. '
  'Results then do not depend on who ran the rig and can be compared directly in the Evaluation GUI. `protocol.py` drives exactly the pipeline the '
  'Experiment GUI uses and writes one standard experiment per case.')
CODE(['python protocol.py --hardware --particle-id FE1 --shape irregular --sample-id dish1 --operator <name> --yes'])
T(['Case', 'Stimulus', 'Measures'], [
    ['idle', 'coils off, 3 s', 'tracker jitter, drift, baseline'],
    ['step_dDDD_uU.UU_rN', 'one coil (0 / 90 / 180 / 270 deg) at duty U for 1 s, with 0.5 s before and 1.5 s after', 'peak and steady speed, breakaway time, direction fidelity, drift back after the pulse'],
    ['ramp_dDDD_uU.UU', 'duty ramped from 0 to U over 4 s toward the direction with most room', 'breakaway duty and the speed-vs-duty curve in one record'],
], widths=[3.5, 6.5, 6], caption='Protocol v1 cases.')
B(['**Scheduling:** lowest duty first; within a duty the direction with most free room runs first, so the next case brings the particle back.',
   '**Room check:** required room = margin + 1.3 x predicted peak speed x pulse length; duties whose predicted speed exceeds the limit are skipped.',
   '**Recovery:** if the particle is lost, re-select it; failing that, pull with the opposite coil while watching the camera. Recovery is never recorded as a case.',
   '**Watchdog:** particle not visible for 0.3 s, within the margin of the edge, or camera stalled: coils off, case aborted.',
   '**Outputs:** `protocol_log.txt`, `protocol_summary.csv/json` (one row per case, plus a linear and square-law fit per direction with a suggested `ACTUATOR_LAW` / `K_PLANT`), and the experiment folders.'])
P('Four runs were needed to make the protocol robust on the real rig. Each failure became a fix:')
T(['Run', 'What happened', 'Fix'], [
    ['1', '-Y at duty 0.3 pulled the particle out of view in 0.2 s; all later cases skipped', 'start at low duties, speed-predicted room, recovery and re-selection'],
    ['2', 'tracker would not lock next to the dark meniscus band (Otsu seed picked the band)', 'dark-threshold seeding with retries'],
    ['3', 'USB bus reset: camera froze silently, Arduino dropped, cases with 0 frames', 'camera-stall detection, safe stop, summary always written'],
    ['4', 'complete: 12 steps + idle + ramp, 0 frames lost, every case valid', 'used for the analysis in Section 13'],
], widths=[1, 8, 7], caption='Protocol development on the rig (14 Nov 2026).')
BREAK()

# =====================================================================================================
H1('13  Experiment campaign on the iron particle FE1')
P('Run 4 (`Experiments/20261114_114637_protocol_FE1/`, 364 MB) contains 14 experiments: idle, 12 single-coil steps at duties 0.05, 0.07 and 0.10 '
  '(two repetitions at 0.10) toward +X, -X and -Y, and a ramp to 0.18 toward -Y. The +Y steps were skipped automatically because the rest position '
  'is only 85 to 140 px from the top edge.')
F('fe1_paths_010.png', 'Paths of the duty-0.10 steps on the first frame. +X pushes about 45 px, -Y about 15 to 20 px, -X barely moves the particle. '
  'After each pulse the meniscus pulls the particle back toward its rest position.', width=14)
F('fe1_step_speed.png', 'Speed along the commanded direction for one step per coil (duty 0.10). The negative speed after the pulse is the meniscus restoring pull.')
F('fe1_duty_speed.png', 'Duty against steady and peak speed, one dot per recorded experiment.')
T(['Coil (pin)', 'Duty 0.05', 'Duty 0.07', 'Duty 0.10 (r1 / r2)', 'Peak at 0.10 px/s', 'Drift back at 0.10 px'], [
    ['+X (D3)', '10.3', '27.1', '29.5 / 16.0', '99 / 121', '-34 / -36'],
    ['-Y (D11)', '4.8', '6.3', '7.9 / 17.2', '48 / 40', '-15 / -20'],
    ['-X (D10)', '0.5', '1.9', '-1.2 / 1.3', '4 / 7', 'about 0'],
    ['+Y (D9)', 'skipped', 'skipped', 'skipped', '-', '-'],
], widths=[2.4, 2, 2, 3.2, 3.2, 3.2], caption='Steady speed in px/s (last 0.5 s of the 1 s pulse), from `protocol_summary.csv`.')
T(['Coil', 'Mean speed during pulse [px/s]', 'Std', '95 % CI half-width', 'n'], [
    ['+X', '23.3', '10.1', '16.1', '4'], ['-Y', '9.7', '5.9', '9.4', '4'], ['-X', '3.0', '1.2', '2.0', '4'],
], widths=[3, 5, 2.5, 4, 1.5], caption='Grouped statistics from the Evaluation GUI comparison report (all duties pooled).')
F('fe1_ramp.png', 'Ramp toward -Y: breakaway at duty 0.033, then a sharp rise to 290 px/s as the particle approaches the coil, where the field gradient is larger.', width=12)
F('fe1_ramp_frames.png', 'Frames from the ramp experiment\'s raw video.')
H2('13.1  What the data say')
B(['**Breakaway is low for FE1** (duty 0.033 on the ramp), and response appears within one or two frames of switch-on (breakaway time 0.03 to 0.06 s).',
   '**The response depends strongly on position.** At the rest position the per-coil gains are about +X 250, -Y 120, -X 6 px/s per unit duty, and the '
   'ramp speed grows sharply as the particle nears the coil. A single `K_PLANT` is not meaningful for this setup until the particle can be tested near '
   'the dish centre.',
   '**Repeatability at the same duty is poor** (+X at 0.10: 29.5 vs 16.0 px/s). The 1 s pulse is short compared with the stick and meniscus effects, and the '
   'meniscus load depends on where the particle ends up.',
   '**Fits against estimated |B|** were computed in the Correlation tab but have wide confidence intervals with this data, and the field axis is an estimate. '
   'They are not interpreted physically here.'])

# =====================================================================================================
H1('14  Software verification')
P('187 automated tests pass (`QT_QPA_PLATFORM=offscreen python -m pytest`, about 34 s on the laptop). They run without hardware: the simulator replaces the '
  'rig and the GUIs run offscreen.')
T(['Test area', 'What is checked'], [
    ['Commands, setpoints, safety', 'validation, independent direction / magnitude, arming, e-stop latch, source ownership, watchdog timeouts, wall and lost-robot guards'],
    ['Controllers and estimators', 'each controller tracks a velocity step on the measured-plant simulator within pinned error bounds; anti-windup; square-law linearisation'],
    ['Inputs', 'keyboard and gamepad mapping, dead zones, disconnect handling, CLI commands and config set'],
    ['Experiment GUI', 'source switching, arm / stop buttons, tracker selection, metadata form, record / pause / resume / stop writes a complete dataset'],
    ['Recording', 'frame count = frames.csv rows, contiguous indices, increasing timestamps, first frame bit-identical (lossless), tick-to-frame alignment within [0, 50 ms], drop counting'],
    ['Estimates', 'bench table and anomalies, solenoid formula equals the original analytical script to 1e-9, superposition, COMSOL import, labelling'],
    ['Validation', 'tampered, truncated, deleted and corrupted files are detected; copies validate'],
    ['Evaluation', 'loading, calibration, offline tracking, kinematics, geometry, fits recover known coefficients inside their CI, episodes, comparison, reports; raw files untouched'],
], widths=[4, 12], caption='Test coverage (24 test files).')

# =====================================================================================================
H1('15  Limitations and what is not yet verified')
B(['Magnetic field and coil current are **model estimates**. No probe or current sensor was used; the supply reading is an operator observation.',
   '**No pixel calibration yet**: every length and speed is in pixels.',
   'The closed-loop controller comparison used **one particle (grey) and one setpoint** (40 px/s, 2 s). Velocity mode has not been tuned for FE1.',
   '`DEAD_TIME_S` (0.07 s) is an estimate, not a measurement.',
   'The FE1 characterisation is valid **at the rest position only**; the +Y coil was not exercised and the -X response was very weak.',
   'Pulses are 1 s with 1 to 2 repetitions. Statistics are indicative, not conclusive.',
   'The offline tracker needs a tight selection box for small dark particles near the meniscus (Section 11.3).',
   'USB stability of the bench (resets) is unresolved on the hardware side.'])

H1('16  Next steps (phase 9)')
N(['Bench preparation: microscope and Arduino on separate USB root ports or a powered hub; check the -X and -Y channel currents on the supply.',
   'Bring the particle\'s rest position nearer the frame centre (flatter meniscus: more liquid, larger or cleaner dish; or move the stage).',
   'Photograph a calibration target (graticule) in the same optical setup and save it in the Calibration library.',
   'Run `protocol.py` on FE1 again with more duty levels and 3 or more repetitions, then on the group\'s own magnetic microparticles with their own ids.',
   'Analyse every run end to end in the Evaluation GUI and export the comparison report (phase 9 acceptance).',
   'Re-identify `ACTUATOR_LAW` / `K_PLANT` per particle from the protocol fit, then add closed-loop velocity cases (protocol v2).',
   'Optional: a field-probe or current-sensor measurement to check the estimate chain; a calibration model for meniscus feedforward.'])
BREAK()

# =====================================================================================================
H1('17  References')
refs = [
    'L. Arcese, M. Fruchard, A. Ferreira, "Adaptive controller and observer for a magnetic microrobot," IEEE Transactions on Robotics, 29(4), 2013.',
    'Q. Fan et al., "Combined magnetic field decoupling and disturbance rejection control of microrobots based on extended state observer," IEEE Robotics and Automation Letters, 7(2), 2022.',
    'Liu, Wang, Fan et al., "Adaptive learning and sliding mode control for a magnetic microrobot precision tracking with uncertainties," IEEE Robotics and Automation Letters, 8(11), 2023.',
    'Jiang et al., "Control and autonomy of microrobots: recent progress," review, 2022.',
    'S. Skogestad, "Simple analytic rules for model reduction and PID controller tuning," Journal of Process Control, 13(4), 291-309, 2003.',
    'K. J. Astrom, T. Hagglund, Advanced PID Control, ISA, 2006.',
    'K. J. Astrom, R. M. Murray, Feedback Systems: An Introduction for Scientists and Engineers, Princeton University Press, 2008.',
    'H. K. Khalil, Nonlinear Systems, 3rd ed., Prentice Hall, 2002.',
    'Z. Gao, "Scaling and bandwidth-parameterization based controller tuning," Proc. American Control Conference, 4989-4996, 2003.',
    'J. Han, "From PID to active disturbance rejection control," IEEE Transactions on Industrial Electronics, 56(3), 900-906, 2009.',
    'B. Armstrong-Helouvry, P. Dupont, C. Canudas de Wit, "A survey of models, analysis tools and compensation methods for the control of machines with friction," Automatica, 30(7), 1083-1138, 1994.',
    'D. J. Griffiths, Introduction to Electrodynamics, 4th ed., 2013, section 6.1 (force on a magnetic dipole).',
]
for i, r_ in enumerate(refs, 1):
    pp = doc.add_paragraph(f'[{i}]  {r_}'); pp.paragraph_format.left_indent = Cm(0.8); pp.paragraph_format.first_line_indent = Cm(-0.8)
P('Software: Python 3.10, OpenCV, NumPy, pandas, Matplotlib, PyQt5, pyfirmata2 (StandardFirmata), pygame, pytest; FFV1 codec via FFmpeg/OpenCV.', size=10)
P('Detailed technical notes in the repository: docs/ARCHITECTURE.md, RESEARCH_MAPPING.md, CONTROL_IMPROVEMENT.md, PLATFORM_ASSESSMENT.md, PHASE1 to PHASE8 reports, '
  'TEST_PROTOCOL.md, HARDWARE_NOTES.md.', size=10)


# =====================================================================================================
H1('Appendix A  How to run everything')
CODE(['# teleoperation (CLI + keyboard + Xbox)',
      'python drive.py                       # simulator',
      'python drive.py --hardware --xbox     # real coils, gamepad',
      '',
      '# Experiment GUI',
      'python experiment_gui/main.py --hardware            # asks for confirmation; outputs off until ARM',
      'python experiment_gui/main.py --sim | --camera-only | --dry-run',
      '',
      '# standard protocol on a particle',
      'python protocol.py --hardware --particle-id FE1 --shape irregular --yes',
      '',
      '# Evaluation GUI (offline)',
      'python evaluation_gui/main.py --all Experiments/20261114_114637_protocol_FE1',
      '',
      '# hardware checks',
      'python camcheck.py                     # camera + tracker, no coils',
      'python pinmap.py --names xplus xminus yplus yminus',
      'python hwtest.py sweep | step --controller pid2 --vref 40',
      '',
      '# validation and tests',
      'python -m shared.data_schema.validate <experiment dir>',
      'QT_QPA_PLATFORM=offscreen python -m pytest',
      '',
      '# both GUIs default to the light theme; --theme dark | system'])

H1('Appendix B  Repository layout')
T(['Path', 'Content'], [
    ['config.py', 'all tunables: pins, camera, tracker, limits, measured plant, controller gains, field method'],
    ['hardware.py, tracker.py', 'camera (by name), port resolution, coil currents, robot tracker (existing, extended)'],
    ['microctl/', 'command pipeline: commands, setpoints, safety, controllers, estimators, plant / simulator, runtime, CLI, inputs'],
    ['drive.py, hwtest.py, pinmap.py, camcheck.py, protocol.py', 'entry points and hardware tools'],
    ['experiment_gui/', 'GUI, coil controller source, experiment manager, recording, magnetic_field estimates, hardware adapters'],
    ['evaluation_gui/', 'loader, GUI tabs, calibration, particle detection / tracking, motion, geometry, magnetic analysis, comparison, export'],
    ['shared/', 'data schema and validator, metadata model, time base, versioning, Qt theme'],
    ['tests/', '187 automated tests'],
    ['docs/', 'technical documentation and this report (docs/report/)'],
    ['Experiments/ (not in git)', 'recorded datasets, e.g. 20261114_114637_protocol_FE1'],
], widths=[5.5, 10.5], caption='Repository structure.')

doc.save(OUT)
print('wrote', OUT, 'figures', FIGN[0], 'tables', TABN[0])
