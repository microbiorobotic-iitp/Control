# Hardware notes

## 2026-11-14: coil pin check (`pinmap.py`)

Setup: Arduino Uno R3 (StandardFirmata 2.5) on /dev/ttyACM0, microscope on /dev/video4, a small grey
elliptical particle (R ~17 px, grey level ~105 on a ~175 background) near the frame centre.  Each configured
coil was energised alone (its PWM pin, direction pin as in `hardware.currents`) while the particle was tracked.

| configured name | pins (pwm/dir) | observed push at duty 0.75 | verdict |
|---|---|---|---|
| xplus | D3 / D2 | 12 px toward +X (7 deg off axis) | correct |
| yplus | D9 / D13 | 10 px toward +Y (19 deg off axis) | correct |
| yminus | D10 / D12 | 13 px toward **-X** (3 deg off axis) | this channel drives the -X coil |
| xminus | D11 / D7 | 0.9 - 2 px (noise) even at duty 1.0 for 2 s | no coil responds on this channel |

Flipping the direction pin of D3 did not change the push direction (induced-moment particle; polarity is
irrelevant for it).  Below duty 0.3 nothing moved at all; at 0.5 only a few px.  This particle is far
weaker than the ones measured in October (grey particle: 75 px/s at duty 0.3), so `K_PLANT` must be
re-identified (`python hwtest.py sweep --duties 0.5 0.75 1.0`) before velocity mode is used, and the
pixel scale is still not calibrated.

Action taken: `config.PINS` re-mapped so that `xminus` = D10/D12 (verified) and `yminus` = D11/D7
(assumed: the only channel left, **unverified**, it produced no motion).  Things to check on the bench
for the -Y coil: its leads into the driver channel fed by D11/D7, the driver channel itself (swap a known
good coil onto it), and the supply current when that channel is on (the bench table says ~1.3 A at duty 0.75
for a connected coil).
