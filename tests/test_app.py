"""Tests with a stick figure in place of BlazePose and a scripted classifier in place of the LSTM."""
import json
import os
import signal
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import core
import extras
import realtime_app as app

CLASSES = ["pull_up", "push_up", "situp", "squat"]


def figure(knee=175.0, lean=5.0):
    """World landmarks of a person seen from the side: knee angle and forward lean in degrees."""
    bend, tilt = np.radians((180 - knee) / 2), np.radians(lean)
    joints = {"hip": np.zeros(3)}
    joints["knee"] = 0.45 * np.array([np.sin(bend), np.cos(bend), 0])
    joints["ankle"] = joints["knee"] + 0.45 * np.array([-np.sin(bend), np.cos(bend), 0])
    joints["shoulder"] = 0.5 * np.array([np.sin(tilt), -np.cos(tilt), 0])
    joints["elbow"] = joints["shoulder"] + [0, 0.28, 0]
    joints["wrist"] = joints["shoulder"] + [0.04, 0.54, 0]
    world = np.zeros((33, 3))
    for side, z in (("left", -0.15), ("right", 0.15)):
        for name, point in joints.items():
            world[core.IDX[f"{side}_{name}"]] = point + [0, 0, z]
    world[core.IDX["nose"]] = joints["shoulder"] + [0.05, -0.2, 0]
    return world


def features(**pose):
    return core.features_from_xyz(figure(**pose)[None])[0]


def squat(t, seconds=2.5, depth=85.0, lean=30.0):
    """Pose at time t of somebody who squats without a break."""
    down = 0.5 - 0.5 * np.cos(2 * np.pi * t / seconds)
    return dict(knee=175 - (175 - depth) * down, lean=5 + (lean - 5) * down)


class Classifier:
    """Gives 95% to the scripted exercise, or nothing for None. The last entry repeats."""

    def __init__(self, script):
        self.meta = dict(exercise_classes=CLASSES, target_fps=core.TARGET_FPS, window_size=core.WINDOW_SIZE)
        self.script = list(script)

    def exercise_probs(self, window):
        name = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return np.array([0.95 * (c == name) for c in CLASSES])

    def good_prob(self, window, exercise):
        return None


# --- counting and form rules ---------------------------------------------------------------

def do_squat(tracker, **kind):
    for i in range(75):
        tracker.update(features(**squat(i / 30, **kind)))


def test_reps_are_counted_and_shallow_ones_are_flagged():
    tracker = core.RepTracker("squat")
    do_squat(tracker)
    assert (tracker.reps, tracker.good_reps, tracker.last_feedback) == (1, 1, [])
    do_squat(tracker, depth=103)
    assert (tracker.reps, tracker.good_reps) == (2, 1)
    assert tracker.last_feedback == ["Go deeper - aim for thighs parallel to the floor"]
    do_squat(tracker, lean=70)
    assert tracker.last_feedback == ["Keep your chest up, you are leaning too far forward"]


def test_what_happens_between_reps_does_not_count_against_the_next_one():
    tracker = core.RepTracker("squat")
    do_squat(tracker)
    for i in range(90):  # bends over with straight legs to pick something up, then stands
        tracker.update(features(knee=172, lean=5 + 80 * np.sin(np.pi * min(i / 60, 1))))
    do_squat(tracker)
    assert (tracker.reps, tracker.last_feedback) == (2, [])


# --- which exercise ------------------------------------------------------------------------

def run_engine(script, predictions):
    engine = app.LiveEngine(Classifier(script))
    for i in range(core.WINDOW_SIZE + engine.INFER_EVERY * predictions):
        engine.push(features(), i / core.TARGET_FPS)
    return engine.exercise


def test_exercise_is_announced_after_steady_predictions():
    assert run_engine(["squat"], 10) == "squat"


def test_two_short_guesses_far_apart_are_not_an_exercise():
    burst = ["squat"] * 4
    assert run_engine([None] * 10 + burst + [None] * 40 + burst + [None], 100) is None


# --- the whole app -------------------------------------------------------------------------

class Pose:
    """Stands in for core.PoseBackend; the person squats all the time."""

    def __init__(self, **options):
        pass

    def process(self, rgb, timestamp_ms):
        world = figure(**squat(timestamp_ms / 1000))
        image = world[:, :2] * 0.45 + [0.5, 0.45]
        return dict(world=world, image=image, visibility=np.ones(33))

    def close(self):
        pass


@pytest.fixture
def run_app(monkeypatch, tmp_path):
    pytest.importorskip("cv2")
    monkeypatch.setattr(core, "PoseBackend", Pose)
    monkeypatch.setattr(app, "Predictor", lambda *a, **k: Classifier(["squat"]))
    monkeypatch.chdir(tmp_path)

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["realtime_app.py", "--no_display", "--no_sound", *map(str, options)])
        app.main()
        sessions = sorted(tmp_path.glob("sessions/*.json"))
        return json.loads(sessions[-1].read_text())["summary"] if sessions else None

    return run


def write_clip(path, seconds, fps=30):
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for _ in range(int(seconds * fps)):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()
    return path


def clip_length(path):
    import cv2
    clip = cv2.VideoCapture(str(path))
    return clip.get(cv2.CAP_PROP_FRAME_COUNT) / clip.get(cv2.CAP_PROP_FPS)


def test_a_recording_is_analysed_from_the_start(run_app, tmp_path):
    summary = run_app("--video", write_clip(tmp_path / "squats.mp4", 15), "--save", tmp_path / "out.mp4")
    assert summary["total_reps"] == 5  # six squats; the first passes while the 2 s window fills
    assert summary["duration_s"] == pytest.approx(15, abs=0.2)
    assert clip_length(tmp_path / "out.mp4") == pytest.approx(15, abs=0.1)


class Webcam:
    """8 pictures a second on a clock of its own. Like some real webcams, it reports no frame rate."""

    def __init__(self, seconds, at_end=None):
        self.now, self.seconds, self.at_end = 1000.0, seconds, at_end

    def __call__(self, source):
        return self

    def isOpened(self):
        return True

    def get(self, prop):
        return -1.0

    def read(self):
        self.now += 1 / 8
        if self.now - 1000 > self.seconds:
            if self.at_end is None:
                return False, None
            self.at_end()
            self.at_end = None
        return True, np.zeros((120, 160, 3), np.uint8)

    def release(self):
        pass


def use_webcam(monkeypatch, camera):
    import cv2
    real = cv2.VideoCapture
    monkeypatch.setattr(cv2, "VideoCapture", lambda source: camera if source == 0 else real(source))
    monkeypatch.setattr(app.time, "time", lambda: camera.now)


def test_a_saved_webcam_session_plays_at_normal_speed(run_app, monkeypatch, tmp_path):
    use_webcam(monkeypatch, Webcam(seconds=12))
    run_app("--no_calibrate", "--save", tmp_path / "out.mp4")
    assert clip_length(tmp_path / "out.mp4") == pytest.approx(12, abs=0.3)


def test_ctrl_c_saves_the_session(run_app, monkeypatch):
    before = signal.getsignal(signal.SIGINT)
    use_webcam(monkeypatch, Webcam(seconds=12, at_end=lambda: os.kill(os.getpid(), signal.SIGINT)))
    assert run_app("--no_calibrate")["total_reps"] >= 2
    assert signal.getsignal(signal.SIGINT) is before


def test_missing_models_are_explained(tmp_path):
    with pytest.raises(SystemExit, match="No trained models"):
        app.Predictor(tmp_path)


# --- calibration ---------------------------------------------------------------------------

def test_calibration_needs_a_still_person_and_shifts_the_lean_limit():
    calibration = extras.Calibrator()
    for i in range(60):  # moving: never finishes
        assert not calibration.update(Pose().process(None, i * 33), features(**squat(i / 30)), i / 30)
    still = figure(lean=9)
    pose = dict(world=still, image=still[:, :2] * 0.45 + [0.5, 0.45], visibility=np.ones(33))
    done = [calibration.update(pose, features(lean=9), 2 + i / 30) for i in range(90)]
    assert done[-1] and calibration.baseline["trunk_incline"] == pytest.approx(9, abs=0.1)
    rule = extras.make_rule_adjuster(calibration.baseline)(core.EXERCISE_RULES["squat"])
    assert rule["checks"][1][3] == pytest.approx(69, abs=0.1)
    assert core.EXERCISE_RULES["squat"]["checks"][1][3] == 60


# --- every form check can fail -------------------------------------------------------------

def movement(exercise, angles, posture=0.0):
    """Feature vectors in which the counted joint follows `angles` and every other angle stays at `posture`."""
    signal_name = core.EXERCISE_RULES[exercise]["signal"]
    columns = [i for i, n in enumerate(core.FEATURE_NAMES)
               if n == signal_name or n.endswith(signal_name.replace("_avg", "_angle"))]
    for angle in angles:
        vector = np.full(core.N_FEATURES, float(posture))
        vector[columns] = angle
        yield vector


@pytest.mark.parametrize("exercise", core.EXERCISE_RULES)
def test_every_form_check_can_pass_and_can_fail(exercise):
    """A check that asks for no more than what counts as a rep would never speak."""
    rule, feedback = core.EXERCISE_RULES[exercise], []
    rest, middle = (175, rule["low"]) if rule["mode"] == "valley" else (0, rule["high"])
    wave = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(121) / 60)
    for turn in np.linspace(middle - 30, middle + 30, 61):
        for posture in (0, 30, 90, 178):
            tracker = core.RepTracker(exercise)
            feedback += [tracker.last_feedback for vector in movement(exercise, rest + (turn - rest) * wave, posture)
                         if tracker.update(vector)]
    assert [] in feedback, "no rep is ever good enough"
    assert set().union(*feedback) == {check[-1] for check in rule["checks"]}


@pytest.mark.parametrize("path, spoken", [
    ([170, 78, 78, 88, 88, 48, 170], []),                    # stalls halfway and then finishes: a good rep
    ([170, 78, 78, 170], ["Curl all the way up"]),           # gives up at the same place
])
def test_a_pause_on_the_way_up_is_not_called_a_shallow_rep(path, spoken):
    from types import SimpleNamespace
    said, tracker = [], core.RepTracker("bicep_curl")
    monitor = extras.MidRepMonitor(SimpleNamespace(say=lambda text, kind: said.append(text)))
    angles = np.interp(np.arange(0, len(path) - 1, 0.1), range(len(path)), path)
    for i, vector in enumerate(movement("bicep_curl", angles)):
        tracker.update(vector)
        monitor.update(vector, SimpleNamespace(tracker=tracker), t=i / core.TARGET_FPS)
    assert said == spoken


# --- downloads and speech ------------------------------------------------------------------

def test_a_changed_pose_model_is_refused(monkeypatch, tmp_path):
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlretrieve", lambda url, path: Path(path).write_bytes(b"not the model"))
    with pytest.raises(RuntimeError, match="SHA-256") as error:
        core.ensure_pose_model("heavy", cache_dir=tmp_path)
    assert "manually" not in str(error.value)                # that advice would lead around the check
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "pose_landmarker_heavy.task").write_bytes(b"swapped later")
    with pytest.raises(RuntimeError, match="SHA-256"):
        core.ensure_pose_model("heavy", cache_dir=tmp_path)


def test_spoken_text_is_never_part_of_a_command(monkeypatch):
    import subprocess
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **options: calls.append((command, options)))
    text = "squat\u2019); Remove-Item x; (\u2019"  # PowerShell also ends a string at a curly quote
    app.Speaker(enabled=False)._speak_powershell(text)
    command, options = calls[0]
    assert not any("Remove-Item" in part for part in command)
    assert options["env"]["FORM_GUARD_TEXT"] == text
