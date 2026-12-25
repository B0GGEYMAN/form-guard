"""
realtime_app.py - live exercise + posture detection with BlazePose.

Run on your own machine (webcam):
    pip install mediapipe opencv-python numpy tensorflow "keras>=3.12.3,!=3.13.*,!=3.14.*"
    python realtime_app.py --models_dir ./outputs
Test on a video file instead of a webcam:
    python realtime_app.py --models_dir ./outputs --video squat.mp4 [--save annotated.mp4] [--no_display]

Only these exercises are recognised by default: situp, push_up, pull_up, squat
(change with --exercises situp,squat  or  --exercises all). The trained model is NOT retrained:
the output probabilities of all other classes are simply masked out.

Voice coaching: spoken corrections after each bad rep (needs `pip install pyttsx3`; falls back to beeps
on Windows without it). Use --no_sound to mute, --no_count to stop the rep-number announcements.

Extras (extras.py): landmark smoothing (--no_smooth to disable) and a saved session summary
(--no_log to disable, --log_dir to choose the folder).

Mid-rep voice cues (--no_midrep to disable) and a standing calibration at start-up
(--no_calibrate to skip; press c to recalibrate). Videos are not calibrated.

Pose model: the exercise models were trained on BlazePose 'heavy' landmarks, so the app uses --pose_variant heavy
by default. 'full' or 'lite' run faster but feed the classifier slightly different landmarks.
The learned form score is hidden unless --form_model is given; form feedback comes from the rule checks.

Keys: q = quit, r = reset rep counter, c = recalibrate. Ctrl+C in the terminal also quits and saves.

Pipeline: webcam -> BlazePose world landmarks -> core.features_from_xyz -> sliding window
          -> exercise classifier -> (form-quality classifier + rule checks) -> overlay
"""
import argparse
import json
import os
import queue
import signal
import threading
import time
from collections import deque

import numpy as np

import core
import extras


# ----------------------------------------------------------------------------
# Model wrapper (TensorFlow imported lazily so the engine can be tested without it)
# ----------------------------------------------------------------------------
DEFAULT_EXERCISES = ("situp", "push_up", "pull_up", "squat")


class Predictor:
    MIN_MASS = 0.40    # if the model puts < 40% of its probability on the allowed exercises -> "unknown"

    def __init__(self, models_dir, allowed=None, use_form_model=False):
        meta_path = os.path.join(models_dir, "model_meta.json")
        if not os.path.exists(meta_path):
            raise SystemExit(f"No trained models in '{models_dir}'. Make them with form_guard_training.ipynb "
                             f"and pass their folder with --models_dir (see README.md).")
        import tensorflow as tf
        with open(meta_path) as f:
            self.meta = json.load(f)
        classes = self.meta["exercise_classes"]
        print("Model classes:", classes)
        if allowed:
            missing = [a for a in allowed if a not in classes]
            if missing:
                print(f"WARNING: these exercises are not in the trained model and cannot be detected: {missing}")
            if not any(a in classes for a in allowed):
                raise SystemExit("None of the requested exercises exist in the trained model.")
        self.mask = np.array([1.0 if (not allowed or c in allowed) else 0.0 for c in classes], dtype=np.float32)
        self.ex_model = tf.keras.models.load_model(os.path.join(models_dir, "exercise_classifier.keras"))
        q_path = os.path.join(models_dir, "form_quality_classifier.keras")
        self.q_model = (tf.keras.models.load_model(q_path)
                        if use_form_model and os.path.exists(q_path) else None)

    def exercise_probs(self, window):                       # window: (W, F) scaled
        raw = np.asarray(self.ex_model(window[None], training=False))[0]
        masked = raw * self.mask
        mass = float(masked.sum())
        if mass < self.MIN_MASS:                            # looks like some other activity / idle
            return np.zeros_like(raw)
        return masked / mass

    def good_prob(self, window, exercise):                  # P(good form) for a Mendeley exercise
        qex = self.meta["quality_exercises"]
        if self.q_model is None or exercise not in qex:
            return None
        onehot = np.zeros((1, len(qex)), dtype=np.float32)
        onehot[0, qex.index(exercise)] = 1.0
        probs = np.asarray(self.q_model([window[None], onehot], training=False))[0]
        return float(probs[self.meta["quality_classes"].index("good")])


# ----------------------------------------------------------------------------
# Engine: all the live logic, independent of cv2 / mediapipe (so it is unit-testable)
# ----------------------------------------------------------------------------
class LiveEngine:
    CONF_THRESHOLD = 0.60      # min smoothed confidence to announce an exercise
    CONFIRM_RUNS = 3           # consecutive agreeing predictions before switching exercise
    INFER_EVERY = 3            # run the models every N sampled frames (~5 Hz at 15 FPS)
    POSE_LOST_SECONDS = 1.5    # clear buffers if no pose for this long

    def __init__(self, predictor):
        self.pred = predictor
        self.classes = predictor.meta["exercise_classes"]
        self.buffer = deque(maxlen=core.WINDOW_SIZE)
        self.prob_hist = deque(maxlen=5)
        self.last_push_t = -1e9
        self.last_pose_t = -1e9
        self.since_infer = 0
        self.candidate, self.candidate_runs = None, 0
        self.exercise, self.confidence = None, 0.0
        self.p_good = None
        self.tracker = None
        self.feedback = []
        self.rule_adjust = None        # set by calibration: f(rule) -> adjusted rule

    # -- public API -----------------------------------------------------------
    def _new_tracker(self, name):
        tr = core.RepTracker(name)
        if self.rule_adjust is not None and tr.rule is not None:
            tr.rule = self.rule_adjust(tr.rule)
        return tr

    def set_rule_adjust(self, fn):
        """Apply a calibration adjustment to the current and all future rep trackers."""
        self.rule_adjust = fn
        if self.tracker is not None and self.tracker.supported:
            self.tracker.rule = fn(core.EXERCISE_RULES[self.tracker.exercise])

    def reset_reps(self):
        if self.exercise:
            self.tracker = self._new_tracker(self.exercise)
            self.feedback = []

    def no_pose(self, t):
        if t - self.last_pose_t > self.POSE_LOST_SECONDS:
            self.buffer.clear()
            self.prob_hist.clear()
            self.p_good = None
            self.candidate, self.candidate_runs = None, 0

    def push(self, raw_feats, t):
        """raw_feats: (N_FEATURES,) raw features of the current frame; t: time in seconds."""
        self.last_pose_t = t
        if self.tracker is not None and self.tracker.update(raw_feats):
            self.feedback = list(self.tracker.last_feedback)
        if t - self.last_push_t >= 1.0 / core.TARGET_FPS - 1e-6:        # resample to TARGET_FPS
            self.last_push_t = t
            self.buffer.append(core.scale_for_model(raw_feats))
            self.since_infer += 1
            if len(self.buffer) == core.WINDOW_SIZE and self.since_infer >= self.INFER_EVERY:
                self.since_infer = 0
                self._infer()

    def status(self):
        s = dict(exercise=self.exercise, confidence=self.confidence, p_good=self.p_good,
                 reps=0, good_reps=0, rule_supported=False, feedback=self.feedback,
                 warming_up=len(self.buffer) < core.WINDOW_SIZE)
        if self.tracker is not None:
            s.update(reps=self.tracker.reps, good_reps=self.tracker.good_reps,
                     rule_supported=self.tracker.supported)
        return s

    # -- internals ------------------------------------------------------------
    def _infer(self):
        window = np.stack(self.buffer)
        self.prob_hist.append(self.pred.exercise_probs(window))
        mean = np.mean(self.prob_hist, axis=0)
        top = int(np.argmax(mean))
        name, conf = self.classes[top], float(mean[top])
        self.confidence = conf if name == self.exercise else self.confidence
        if conf >= self.CONF_THRESHOLD:
            if name == self.candidate:
                self.candidate_runs += 1
            else:
                self.candidate, self.candidate_runs = name, 1
            if name != self.exercise and self.candidate_runs >= self.CONFIRM_RUNS:
                self.exercise, self.confidence = name, conf
                self.tracker = self._new_tracker(name)
                self.feedback, self.p_good = [], None
            elif name == self.exercise:
                self.confidence = conf
        else:
            self.candidate, self.candidate_runs = None, 0               # the runs must be consecutive
        g = self.pred.good_prob(window, self.exercise) if self.exercise else None
        if g is not None:
            self.p_good = g if self.p_good is None else 0.7 * self.p_good + 0.3 * g


def form_verdict(status):
    """Combine the learned form model and rule feedback into (label, colour BGR, messages)."""
    msgs = list(status["feedback"])
    p = status["p_good"]
    if p is None:
        if status["rule_supported"] and status["reps"] > 0:
            return ("GOOD REP" if not msgs else "FIX FORM"), ((0, 200, 0) if not msgs else (0, 140, 255)), msgs
        return "form check: n/a", (200, 200, 200), msgs
    if p >= 0.6 and not msgs:
        return f"GOOD FORM ({p:.0%})", (0, 200, 0), msgs
    if p <= 0.4:
        if not msgs:
            msgs = ["Form looks off - check your posture"]
        return f"BAD FORM ({1 - p:.0%})", (0, 0, 230), msgs
    return f"OK ({p:.0%} good)", (0, 200, 255), msgs


# ----------------------------------------------------------------------------
# Audio coaching (runs in a background thread so the video never stutters)
# ----------------------------------------------------------------------------
class Speaker:
    """Voice worker. say(text, kind) never blocks; only the newest message is kept.
    Backends tried in order: pyttsx3 (new engine per message) -> Windows PowerShell speech -> beeps."""

    def __init__(self, enabled=True, rate=175):
        self.enabled, self.rate = enabled, rate
        self.q = queue.Queue(maxsize=1)
        self.mode = "off"
        if not enabled:
            print("[audio] muted (--no_sound)")
            return
        self.modes = []
        try:
            import pyttsx3                                            # noqa: F401
            self.modes.append("pyttsx3")
        except Exception:
            print("[audio] pyttsx3 is NOT installed in this environment (pip install pyttsx3)")
        if os.name == "nt":
            self.modes += ["powershell", "beep"]
        if not self.modes:
            print("[audio] no audio backend available - running silent")
            return
        self.mode = self.modes[0]
        print(f"[audio] backend: {self.mode}")
        threading.Thread(target=self._worker, daemon=True).start()
        self.say("Voice coach ready", "info")

    def say(self, text, kind="info"):
        print(f"[voice] {text}")                                      # always visible in the terminal
        if self.mode == "off":
            return
        try:
            self.q.get_nowait()                                       # drop an older, unspoken message
        except queue.Empty:
            pass
        try:
            self.q.put_nowait((text, kind))
        except queue.Full:
            pass

    # -- backends ---------------------------------------------------------------
    def _speak_pyttsx3(self, text):
        import pyttsx3
        engine = pyttsx3.init()                                       # fresh engine each time (avoids hangs)
        engine.setProperty("rate", self.rate)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    def _speak_powershell(self, text):
        import subprocess
        rate = max(-10, min(10, round((self.rate - 175) / 15)))
        cmd = ("Add-Type -AssemblyName System.Speech; "
               "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
               f"$s.Rate = {rate}; $s.Speak($env:FORM_GUARD_TEXT)")      # as data, never as part of the command
        subprocess.run(["powershell", "-NoProfile", "-Command", cmd], check=True,
                       env={**os.environ, "FORM_GUARD_TEXT": text},
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    @staticmethod
    def _beep(kind):
        import winsound
        winsound.Beep({"good": 1200, "bad": 400}.get(kind, 800), 500 if kind == "bad" else 250)

    def _worker(self):
        try:                                                          # COM must be initialised in this thread
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            try:
                import comtypes
                comtypes.CoInitialize()
            except Exception:
                pass
        while True:
            text, kind = self.q.get()
            if text is None:
                break
            while True:
                try:
                    if self.mode == "pyttsx3":
                        self._speak_pyttsx3(text)
                    elif self.mode == "powershell":
                        self._speak_powershell(text)
                    else:
                        self._beep(kind)
                    break
                except Exception as e:                                # fall through to the next backend
                    print(f"[audio] {self.mode} failed: {e!r}")
                    nxt = self.modes.index(self.mode) + 1
                    if nxt >= len(self.modes):
                        print("[audio] all backends failed - audio disabled")
                        self.mode = "off"
                        return
                    self.mode = self.modes[nxt]
                    print(f"[audio] switching to: {self.mode}")

    def close(self):
        if self.mode != "off":
            try:
                self.q.put_nowait((None, None))
            except queue.Full:
                pass


class CueManager:
    """Turns the engine status into short spoken cues."""
    MIN_GAP = 2.0          # seconds between two spoken messages
    BAD_FORM_GAP = 10.0    # seconds between generic "check your form" warnings

    def __init__(self, speaker, count_reps=True, mid=None):
        self.sp, self.count_reps, self.mid = speaker, count_reps, mid   # mid: MidRepMonitor or None
        self.reset()

    def reset(self):
        self.last_ex, self.last_reps = None, 0
        self.last_say_t = self.last_bad_t = -1e9

    @staticmethod
    def _clean(msg):
        return msg.replace(" - ", ", ").replace("~", "about ").replace("(", "").replace(")", "")

    def _say(self, text, kind, t):
        self.sp.say(text, kind)
        self.last_say_t = t

    def update(self, status, t=None):
        t = time.time() if t is None else t
        ex, reps = status["exercise"], status["reps"]
        if ex and ex != self.last_ex:
            self.last_ex, self.last_reps = ex, reps
            self._say(ex.replace("_", " ") + " detected", "info", t)
            return
        if reps < self.last_reps:                                       # counter was reset
            self.last_reps = reps
        if reps > self.last_reps:                                       # a rep just finished
            self.last_reps = reps
            msgs = status["feedback"]
            already = getattr(self.mid, "fired", set()) if self.mid is not None else set()
            new = [m for m in msgs if m not in already]                 # skip faults already cued mid-rep
            if new:
                self._say(". ".join(self._clean(m) for m in new[:2]), "bad", t)
            elif msgs:
                pass                                                    # everything was already announced
            elif self.count_reps:
                self._say(str(reps), "good", t)
            return
        p = status["p_good"]
        if (p is not None and p <= 0.35 and t - self.last_bad_t > self.BAD_FORM_GAP
                and t - self.last_say_t > self.MIN_GAP):
            self.last_bad_t = t
            self._say("Check your form", "bad", t)


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def draw_overlay(frame, pose, status):
    import cv2
    h, w = frame.shape[:2]
    if pose is not None:
        pts = (pose["image"] * [w, h]).astype(int)
        for a, b in core.POSE_CONNECTIONS:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 255, 0), 2)
        for p in pts[11:]:
            cv2.circle(frame, tuple(p), 4, (0, 255, 0), -1)
    label, colour, msgs = form_verdict(status)
    panel_h = 110 + 26 * len(msgs[:3])
    cv2.rectangle(frame, (0, 0), (min(w, 520), panel_h), (0, 0, 0), -1)
    if status["exercise"]:
        title = f"{status['exercise'].replace('_', ' ').upper()}  ({status['confidence']:.0%})"
    else:
        title = "Warming up..." if status["warming_up"] else "Detecting exercise..."
    cv2.putText(frame, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(frame, f"Reps: {status['reps']}  (good: {status['good_reps']})", (12, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, label, (12, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    for i, m in enumerate(msgs[:3]):
        cv2.putText(frame, "- " + m, (12, 120 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
    return frame


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", default="./outputs")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="analyse a video file instead of the webcam")
    ap.add_argument("--save", default=None, help="write the annotated video to this path")
    ap.add_argument("--no_display", action="store_true")
    ap.add_argument("--exercises", default=",".join(DEFAULT_EXERCISES),
                    help="comma-separated exercises to recognise, or 'all' (default: situp,push_up,pull_up,squat)")
    ap.add_argument("--no_sound", action="store_true", help="mute the voice coach")
    ap.add_argument("--no_count", action="store_true", help="do not announce rep numbers")
    ap.add_argument("--voice_rate", type=int, default=175, help="speech speed (words per minute)")
    ap.add_argument("--test_sound", action="store_true", help="speak a test sentence and exit")
    ap.add_argument("--no_smooth", action="store_true", help="disable landmark smoothing")
    ap.add_argument("--no_log", action="store_true", help="do not save a session summary")
    ap.add_argument("--log_dir", default="sessions", help="folder for session summaries")
    ap.add_argument("--no_midrep", action="store_true", help="only speak corrections after the rep")
    ap.add_argument("--no_calibrate", action="store_true", help="skip the standing calibration at start")
    ap.add_argument("--pose_variant", default="heavy", choices=["lite", "full", "heavy"],
                    help="BlazePose model. Must match the variant used for training (the models were trained on 'heavy')")
    ap.add_argument("--form_model", action="store_true",
                    help="also show the learned good/bad form score (about 60%% accurate on test data, so off by default)")
    ap.add_argument("--pose_model", default=None, help="path to pose_landmarker_*.task (optional)")
    args = ap.parse_args()
    if args.test_sound:
        sp = Speaker(True, args.voice_rate)
        sp.say("Testing the voice coach. Go deeper, aim for thighs parallel to the floor.", "bad")
        time.sleep(8)
        return

    allowed = None if args.exercises.strip().lower() == "all" else \
        {e.strip() for e in args.exercises.split(",") if e.strip()}
    predictor = Predictor(args.models_dir, allowed, use_form_model=args.form_model)
    for key, val in (("target_fps", core.TARGET_FPS), ("window_size", core.WINDOW_SIZE)):
        if predictor.meta.get(key) != val:
            raise SystemExit(f"model_meta.json {key}={predictor.meta.get(key)} != core.py {val}. "
                             f"Use the same core.py that was used for training.")
    engine = LiveEngine(predictor)
    speaker = Speaker(enabled=not args.no_sound, rate=args.voice_rate)
    midrep = None if args.no_midrep else extras.MidRepMonitor(speaker)
    coach = CueManager(speaker, count_reps=not args.no_count, mid=midrep)
    # A recording rarely starts with somebody standing still, and waiting for that skips its first 30 seconds.
    calib = None if args.no_calibrate or args.video else extras.Calibrator(speaker)
    backend = core.PoseBackend(model_path=args.pose_model, variant=args.pose_variant)
    print(f"[pose] BlazePose variant: {args.pose_variant}")
    smoother = None if args.no_smooth else extras.LandmarkSmoother()
    logger = None if args.no_log else extras.SessionLogger(args.log_dir)

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the video source.")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(src_fps) or src_fps < 1:                         # some webcams report 0 or -1
        src_fps = 30.0
    writer, written, frame_idx, t0, fps_t, fps = None, 0, 0, time.time(), time.time(), 0.0

    # Ctrl+C ends the session like q does, so that the summary and the video are saved. It is the only way
    # to stop a webcam session with --no_display. A second Ctrl+C works as usual.
    stop, usual = [], signal.getsignal(signal.SIGINT)

    def on_ctrl_c(*_):
        stop.append(True)
        signal.signal(signal.SIGINT, usual)
    signal.signal(signal.SIGINT, on_ctrl_c)

    while not stop:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / src_fps if args.video else time.time() - t0     # video time vs wall clock
        pose = backend.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(t * 1000))
        feats = None
        calibrating = calib is not None and calib.active
        if core.pose_is_usable(pose):
            world = pose["world"] if smoother is None else smoother(pose["world"], t)
            feats = core.features_from_xyz(world[None])[0]
            if calibrating:
                if calib.update(pose, feats, t) and calib.baseline:
                    engine.set_rule_adjust(extras.make_rule_adjuster(calib.baseline))
            else:
                engine.push(feats, t)
        else:
            if calibrating:
                calib.update(None, None, t)
            engine.no_pose(t)
            pose = None
        status = engine.status()
        coach.update(status)
        if midrep is not None and feats is not None and not calibrating:
            midrep.update(feats, engine, t)
        if logger:
            logger.update(status, t)
        frame = draw_overlay(frame, pose, status)
        if calib is not None and calib.active:
            calib.draw(frame)

        frame_idx += 1
        if frame_idx % 15 == 0:
            fps, fps_t = 15 / max(time.time() - fps_t, 1e-6), time.time()
        cv2.putText(frame, f"{fps:.0f} FPS", (frame.shape[1] - 110, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (200, 200, 200), 1)
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps,
                                         (frame.shape[1], frame.shape[0]))
            while written <= round(t * src_fps):    # a webcam is analysed at a varying rate: keep to the clock
                writer.write(frame)
                written += 1
        if not args.no_display:
            cv2.imshow("Exercise & posture coach", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("r"):
                engine.reset_reps()
                coach.reset()
            if k == ord("c"):
                calib = extras.Calibrator(speaker)

    signal.signal(signal.SIGINT, usual)
    cap.release()
    if writer:
        writer.release()
    backend.close()
    coach.sp.close()
    if logger:
        logger.finish()
    cv2.destroyAllWindows()
    s = engine.status()
    print(f"Final: exercise={s['exercise']} reps={s['reps']} good_reps={s['good_reps']}")


if __name__ == "__main__":
    main()
