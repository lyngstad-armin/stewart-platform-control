# Encoders: how it fits together

Pico (firmware/main.py + as5600.py)
- Reads all six AS5600s every pass of the loop and counts whole turns.
- Sends counts only when asked (READ 0x14), so replies can never pile up.
- Stops the motors if no command arrives for 250 ms (CMD_TIMEOUT_MS).
- Sends a random session id each boot, so the PC can tell the Pico restarted.
- Flags a leg (stops runs, blocks Calibrate) only for: no magnet detected,
  3 failed I2C reads in a row, or no encoder on its channel. Magnet too
  weak / too strong is shown in the Encoders tab but doesn't block anything.
- DIAG (0x15) returns per-leg magnet status, gain (AGC) and I2C error count.
- ENC_CHANNELS = None uses the channels where an AS5600 answers, in order,
  same as encoder_test.py. Bus setup is the same as the test too.

PC (enc_link.py)
- EncCommand = your Command + a reader thread. Each MOTOR() is followed by READ().
- encoder_cal.json: per-leg sign, mm per motor turn and the angle at home.
  Expected about 4.17 mm per turn (400 steps / 96 steps per mm).
- Every control loop (timeline, Return to 0, SpaceMouse, Waves) keeps an
  estimate of where each leg is, from the step rates sent and how long each
  ran. It sends the speed that takes that estimate to the next planned point.
- Closed loop (connection bar, on by default when Encoders is ticked): each
  encoder reading moves that estimate 25% of the way to the measurement
  (at most 0.1 mm per reading, dead band 0.015 mm, growing with leg speed).
  The next speeds then make up the difference. Missed steps get put back.
- Fault check, closed loop or not: stops if a leg is more than 1.5 mm
  (+ speed x 30 ms) off for 4 ticks in a row, if data stops for 0.5 s,
  if a magnet goes bad, or if the Pico restarts.
- Before every run: read the encoders, run forward kinematics, rewrite
  last_pose.json from the measurement. After every run: the same.
- After a Pico restart only the angle within one turn is known. The whole
  turns are recovered from the saved pose. That only works if no leg moved
  more than about 1.2 mm (0.3 turn) while the Pico was off; otherwise it
  refuses, and you use Set home here.

Encoders tab (encoder_panel.py)
- Table: angle, turns from home, extension, error, closed-loop correction
  this run, magnet status. Plots: extension (encoders solid, expected dashed)
  and error with the 1.5 mm fault line. Shows data from whichever tab is running.
- Monitor: reads the encoders while idle, motors off. Before calibration the
  plot shows raw turns; the magnet/gain columns say why a leg is flagged.
- Set home here: platform is at home now -> encoders and saved pose agree.
- Calibrate: moves each leg 3 mm out and back, learns direction and mm per turn,
  finds which encoder each leg turns (any wiring order is fine; it's saved
  in encoder_cal.json).

Bring-up
1. Copy firmware/as5600.py and firmware/main.py to the Pico.
2. Tick Encoders. Put the platform at home, Encoders tab -> Calibrate.
3. Monitor, move a leg by hand: the right row moves, extension sign is right.
4. First runs: untick Closed loop and watch the error plot. Tick it when the
   error looks sane.
