"""
extras.py - optional upgrades for realtime_app.py

1. LandmarkSmoother : One Euro filter on the 3-D pose landmarks (less jitter -> steadier angles and rep counting)
2. SessionLogger    : records every rep (exercise, good/bad, faults) and writes a summary + JSON/CSV at the end
"""
import csv
import json
import math
import os
import time
from collections import Counter

import numpy as np


# ----------------------------------------------------------------------------
# 1. Smoothing
# ----------------------------------------------------------------------------
class LandmarkSmoother:
    """One Euro filter (Casiez et al. 2012) applied to an (N, 3) array of landmarks.
    Low speed -> strong smoothing (kills jitter). High speed -> weak smoothing (no lag on real movement).
    min_cutoff : lower = smoother when still      beta : higher = less lag when moving fast
    Coordinates are in metres (BlazePose world landmarks)."""

    def __init__(self, min_cutoff=2.0, beta=20.0, d_cutoff=1.0, max_gap=1.0):
        self.min_cutoff, self.beta, self.d_cutoff, self.max_gap = min_cutoff, beta, d_cutoff, max_gap
        self.reset()

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x_prev is None or t - self.t_prev > self.max_gap or x.shape != self.x_prev.shape:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t   # (re)start after a gap
            return x.astype(np.float32)
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * cutoff)) / dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat.astype(np.float32)


# ----------------------------------------------------------------------------
# 2. Session log + summary
# ----------------------------------------------------------------------------
class SessionLogger:
    def __init__(self, out_dir="sessions"):
        self.out_dir = out_dir
        self.t = 0.0                         # session time in seconds (of the video, if one is analysed)
        self.reps = []                       # dicts: t, exercise, rep, good, faults
        self.last_ex, self.last_reps = None, 0

    def update(self, status, t):
        """Call once per frame with engine.status() and the session time."""
        self.t = t
        ex, n = status["exercise"], status["reps"]
        if ex != self.last_ex:
            self.last_ex, self.last_reps = ex, n
            return
        if n < self.last_reps:               # counter was reset with 'r'
            self.last_reps = n
        if n > self.last_reps:
            faults = list(status["feedback"])
            for k in range(self.last_reps + 1, n + 1):
                self.reps.append(dict(t=round(t, 1), exercise=ex, rep=k,
                                      good=not faults, faults=faults if k == n else []))
            self.last_reps = n

    def summary(self):
        total = len(self.reps)
        good = sum(r["good"] for r in self.reps)
        per_ex = {}
        for r in self.reps:
            d = per_ex.setdefault(r["exercise"], dict(reps=0, good=0))
            d["reps"] += 1
            d["good"] += int(r["good"])
        faults = Counter(f for r in self.reps for f in r["faults"])
        return dict(duration_s=round(self.t, 1), total_reps=total, good_reps=good,
                    good_pct=round(100 * good / total, 1) if total else None,
                    per_exercise=per_ex, common_faults=faults.most_common(3))

    def finish(self):
        s = self.summary()
        print("\n=========== SESSION SUMMARY ===========")
        print(f"Duration     : {s['duration_s'] / 60:.1f} min")
        print(f"Total reps   : {s['total_reps']}  (good: {s['good_reps']}"
              + (f", {s['good_pct']}%" if s['good_pct'] is not None else "") + ")")
        for ex, d in s["per_exercise"].items():
            print(f"  {ex:<10}: {d['reps']} reps, {d['good']} good")
        if s["common_faults"]:
            print("Most common faults:")
            for f, c in s["common_faults"]:
                print(f"  {c}x  {f}")
        if not s["total_reps"]:
            print("(no completed reps recorded - nothing saved)")
            return None
        os.makedirs(self.out_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        jpath = os.path.join(self.out_dir, f"session_{stamp}.json")
        cpath = os.path.join(self.out_dir, f"session_{stamp}.csv")
        with open(jpath, "w") as f:
            json.dump(dict(summary=s, reps=self.reps), f, indent=2)
        with open(cpath, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "exercise", "rep", "good", "fault"])
            for r in self.reps:
                w.writerow([r["t"], r["exercise"], r["rep"], int(r["good"]), "; ".join(r["faults"])])
        print(f"Saved: {jpath}\n       {cpath}")
        return jpath


# ----------------------------------------------------------------------------
# 3. Mid-rep voice cues
# ----------------------------------------------------------------------------
import copy  # noqa: E402


def _core():
    import core
    return core


SHORT_CUES = {                                   # short phrases are easier to follow mid-movement
    "Go deeper - aim for thighs parallel to the floor": "Go deeper",
    "Keep your chest up, you are leaning too far forward": "Chest up",
    "Lower your chest further (bend elbows to ~90 degrees)": "Lower your chest",
    "Keep hips in line - do not sag or pike": "Keep hips in line",
    "Come up higher - curl your torso toward your knees": "Come up higher",
    "Pull higher - chin over the bar": "Pull higher",
    "Lower fully between reps (arms nearly straight)": "Lower fully",
}


def short_cue(msg):
    return SHORT_CUES.get(msg, msg.replace(" - ", ", ").replace("~", "about ").replace("(", "").replace(")", ""))


class MidRepMonitor:
    """Speaks a correction DURING the rep instead of only after it.
      * 'instant' faults (leaning too far, hips sagging) -> as soon as they persist for a few frames
      * 'must-reach' faults (not deep enough, not high enough) -> at the turning point (bottom/top of the rep)
    It reads the live rules from engine.tracker.rule, so it always matches the on-screen rep logic
    (including any calibration adjustment). Each message is spoken at most once per rep."""
    MARGIN = 6.0      # degrees the signal must move back from its extreme to count as 'turning point'
    PERSIST = 3       # frames an instant fault must persist
    MIN_GAP = 1.5     # seconds between two mid-rep cues
    ALPHA = 0.4       # same smoothing as core.RepTracker

    def __init__(self, speaker):
        self.sp = speaker
        self.last_t = -1e9
        self._full_reset()

    def _full_reset(self):
        self.ex, self.reps, self.ema = None, 0, None
        self._rep_reset()

    def _rep_reset(self):
        self.extreme_hit, self.ext, self.turned = False, None, False
        self.stats, self.counters, self.fired = {}, {}, set()

    def update(self, feats, engine, t=None):
        t = time.time() if t is None else t
        tr = engine.tracker
        if tr is None or not tr.supported:
            self._full_reset()
            return []
        if tr.exercise != self.ex or tr.reps < self.reps:               # new exercise or 'r' reset
            self._full_reset()
            self.ex, self.reps = tr.exercise, tr.reps
        if tr.reps > self.reps:                                         # a rep just finished
            self.reps = tr.reps
            self._rep_reset()

        rule, sig = tr.rule, _core().derived_signals(feats)
        raw = sig[rule["signal"]]
        self.ema = raw if self.ema is None else self.ALPHA * raw + (1 - self.ALPHA) * self.ema
        s, low, high = self.ema, rule["low"], rule["high"]
        valley = rule["mode"] == "valley"
        active = (s < high) if valley else (s > low)
        if not active and not self.extreme_hit:                         # resting at the top of the rep
            self._rep_reset()
            return []
        if not active:
            return []

        for k, v in sig.items():
            lo, hi = self.stats.get(k, (v, v))
            self.stats[k] = (min(lo, v), max(hi, v))
        if (s < low) if valley else (s > high):
            self.extreme_hit = True
            self.ext = s if self.ext is None else (min(self.ext, s) if valley else max(self.ext, s))
        if self.extreme_hit and not self.turned and self.ext is not None:
            if (s > self.ext + self.MARGIN) if valley else (s < self.ext - self.MARGIN):
                self.turned = True

        cands = []
        for feat, agg, op, thr, msg in rule["checks"]:
            if (agg, op) in (("max", "<="), ("min", ">=")):             # instant fault
                bad = sig[feat] > thr if agg == "max" else sig[feat] < thr
                self.counters[msg] = self.counters.get(msg, 0) + 1 if bad else 0
                if self.counters[msg] >= self.PERSIST:
                    cands.append(msg)
            elif self.turned and ((valley and (agg, op) == ("min", "<=")) or
                                  (not valley and (agg, op) == ("max", ">="))):
                lo, hi = self.stats[feat]
                value = lo if agg == "min" else hi
                if not (value <= thr if op == "<=" else value >= thr):
                    cands.append(msg)
        for msg in cands:
            if msg in self.fired:
                continue
            if t - self.last_t < self.MIN_GAP:
                break
            self.fired.add(msg)
            self.last_t = t
            self.sp.say(short_cue(msg), "bad")
            return [msg]
        return []


# ----------------------------------------------------------------------------
# 4. Standing calibration
# ----------------------------------------------------------------------------
class Calibrator:
    """Asks the user to stand straight and still for a few seconds, checks the camera set-up, and measures
    the standing baseline. The baseline shifts the posture thresholds of the rule checks (NOT the model
    input), so a tilted camera or a naturally different posture does not trigger false 'lean' warnings."""
    HOLD_S = 2.5           # seconds of stillness needed
    STILL_STD = 3.0        # degrees: max std-dev of the key angles while holding still
    TIMEOUT_S = 30.0       # give up (and run uncalibrated) after this long
    SAY_GAP = 4.0

    def __init__(self, speaker=None):
        self.sp = speaker
        self.active, self.baseline = True, None
        self.msg, self.progress = "Stand straight, facing the camera sideways, and hold still", 0.0
        self.start_t, self.buf = None, []
        self._said = {}

    def _say(self, text, t):
        if self.sp is not None and t - self._said.get(text, -1e9) > self.SAY_GAP:
            self._said[text] = t
            self.sp.say(text, "info")

    def _fail(self, text, t):
        self.buf, self.progress, self.msg = [], 0.0, text
        self._say(text, t)

    def update(self, pose, feats, t):
        """Returns True when calibration has finished (successfully or by timeout)."""
        if not self.active:
            return True
        self.start_t = t if self.start_t is None else self.start_t
        if t - self.start_t > self.TIMEOUT_S:
            self.active, self.msg = False, "Calibration skipped"
            self._say("Calibration skipped", t)
            print("[calibration] timed out - continuing with default thresholds")
            return True
        if pose is None or feats is None:
            self._fail("Step into view", t)
            return False
        vis, img = pose["visibility"], pose["image"]
        key = [11, 12, 27, 28]                                          # shoulders, ankles
        if vis[key].min() < 0.5 or not (0.0 <= img[27:29, 1].max() <= 1.0) or img[0, 1] < 0.0:
            self._fail("Show your whole body", t)
            return False
        height = float(img[27:29, 1].mean() - img[0, 1])               # head-to-ankle height in the frame
        if height > 0.95:
            self._fail("Step back", t)
            return False
        if height < 0.45:
            self._fail("Move closer", t)
            return False
        sig = _core().derived_signals(feats)
        if sig["knee_avg"] < 160 or sig["hip_avg"] < 160:
            self._fail("Stand up straight", t)
            return False

        self.buf.append((t, sig["trunk_incline"], sig["knee_avg"], sig["hip_avg"], sig["body_line_angle"],
                         sig["elbow_avg"]))
        self.msg = "Hold still..."
        if len(self.buf) == 1:
            self._say("Hold still", t)
        arr = np.array(self.buf)
        if arr[:, 1:4].std(axis=0).max() > self.STILL_STD:             # moved: restart the hold
            self.buf = self.buf[-1:]
            self.progress = 0.0
            return False
        span = arr[-1, 0] - arr[0, 0]
        self.progress = min(1.0, span / self.HOLD_S)
        if span >= self.HOLD_S:
            med = np.median(arr[:, 1:], axis=0)
            self.baseline = dict(trunk_incline=float(med[0]), knee_avg=float(med[1]), hip_avg=float(med[2]),
                                 body_line_angle=float(med[3]), elbow_avg=float(med[4]))
            self.active, self.msg, self.progress = False, "Calibration done", 1.0
            self._say("Calibration done", t + 99)
            print("[calibration] baseline:", {k: round(v, 1) for k, v in self.baseline.items()})
            return True
        return False

    def draw(self, frame):
        import cv2
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 90), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, "CALIBRATION: " + self.msg, (12, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 200, 255), 2)
        cv2.rectangle(frame, (12, h - 35), (w - 12, h - 15), (80, 80, 80), 1)
        cv2.rectangle(frame, (12, h - 35), (12 + int((w - 24) * self.progress), h - 15), (0, 200, 0), -1)
        return frame


def make_rule_adjuster(baseline):
    """Returns f(rule) -> a copy of the rule with posture thresholds shifted by the user's standing baseline.
      trunk_incline checks : +baseline lean (camera tilt / natural posture), capped at 12 degrees
      body_line_angle checks: -(180 - baseline) (natural sway), capped at 8 degrees"""
    off_trunk = float(np.clip(baseline["trunk_incline"], 0.0, 12.0))
    off_line = float(np.clip(180.0 - baseline["body_line_angle"], 0.0, 8.0))

    def adjust(rule):
        r = copy.deepcopy(rule)
        checks = []
        for feat, agg, op, thr, msg in r["checks"]:
            if feat == "trunk_incline":
                thr += off_trunk
            elif feat == "body_line_angle":
                thr -= off_line
            checks.append((feat, agg, op, thr, msg))
        r["checks"] = checks
        return r
    return adjust
