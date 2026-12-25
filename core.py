"""
core.py  -  shared logic for training (Colab notebook) AND the real-time app.

Everything that turns BlazePose landmarks into model input lives here, so the
training pipeline and the live app can never drift apart.

Landmark convention
-------------------
We use BlazePose *world* landmarks (metric 3D, origin at the hip centre,
independent of image size / camera aspect ratio).  Your original landmarks.csv
is in the same convention (hip-centred, ~cm units), so both datasets and the
live webcam stream are directly comparable.  All features are angles or
torso-normalised ratios, so the metre-vs-cm difference does not matter.
"""
import numpy as np

# ----------------------------------------------------------------------------
# Global settings (saved into model_meta.json at training time)
# ----------------------------------------------------------------------------
TARGET_FPS = 15          # every video / live stream is resampled to this rate
WINDOW_SIZE = 30         # frames per sequence  -> 2 seconds at 15 FPS
WINDOW_STRIDE = 5        # stride when cutting training windows
MIN_FRAMES = 15          # videos shorter than this are skipped
ANGLE_SCALE = 180.0      # angle features are divided by this before the model

# BlazePose landmark order (index 0..32). Names match your landmarks.csv columns
LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky_1", "right_pinky_1",
    "left_index_1", "right_index_1", "left_thumb_2", "right_thumb_2",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]
IDX = {n: i for i, n in enumerate(LANDMARK_NAMES)}

# Joint angles: angle at the MIDDLE joint
ANGLE_DEFS = {
    "left_elbow_angle": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow_angle": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder_angle": ("left_elbow", "left_shoulder", "left_hip"),
    "right_shoulder_angle": ("right_elbow", "right_shoulder", "right_hip"),
    "left_hip_angle": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip_angle": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee_angle": ("left_hip", "left_knee", "left_ankle"),
    "right_knee_angle": ("right_hip", "right_knee", "right_ankle"),
}
ANGLE_FEATURES = list(ANGLE_DEFS) + ["body_line_angle", "trunk_incline"]
RATIO_FEATURES = [
    "wrist_to_shoulder_L", "wrist_to_shoulder_R",
    "ankle_to_hip_L", "ankle_to_hip_R",
    "ankle_spread", "wrist_spread",
    "wrist_height_L", "wrist_height_R",
]
FEATURE_NAMES = ANGLE_FEATURES + RATIO_FEATURES
N_FEATURES = len(FEATURE_NAMES)
_ANGLE_COLS = [FEATURE_NAMES.index(n) for n in ANGLE_FEATURES]


# ----------------------------------------------------------------------------
# Landmarks -> features
# ----------------------------------------------------------------------------
def _angle(a, b, c):
    """Angle (degrees) at b for points a-b-c. Works on (N,3) arrays."""
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def xyz_from_dataframe(df):
    """DataFrame with x_<name>, y_<name>, z_<name> columns -> (N, 33, 3) array."""
    out = np.zeros((len(df), len(LANDMARK_NAMES), 3), dtype=np.float64)
    for i, n in enumerate(LANDMARK_NAMES):
        out[:, i, 0] = df[f"x_{n}"].values
        out[:, i, 1] = df[f"y_{n}"].values
        out[:, i, 2] = df[f"z_{n}"].values
    return out


def features_from_xyz(xyz):
    """(N, 33, 3) world landmarks -> (N, N_FEATURES) float32 raw features
    (angles in degrees, ratios normalised by torso length)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    P = lambda n: xyz[:, IDX[n], :]
    sh_mid = (P("left_shoulder") + P("right_shoulder")) / 2
    hip_mid = (P("left_hip") + P("right_hip")) / 2
    ank_mid = (P("left_ankle") + P("right_ankle")) / 2
    torso_vec = sh_mid - hip_mid
    torso = np.linalg.norm(torso_vec, axis=-1) + 1e-6

    f = {}
    for name, (a, b, c) in ANGLE_DEFS.items():
        f[name] = _angle(P(a), P(b), P(c))
    f["body_line_angle"] = _angle(sh_mid, hip_mid, ank_mid)      # ~180 = straight body
    up = np.array([0.0, -1.0, 0.0])                              # image "up" (y points down)
    f["trunk_incline"] = np.degrees(np.arccos(np.clip(torso_vec @ up / torso, -1, 1)))

    n = lambda a, b: np.linalg.norm(P(a) - P(b), axis=-1) / torso
    f["wrist_to_shoulder_L"] = n("left_wrist", "left_shoulder")
    f["wrist_to_shoulder_R"] = n("right_wrist", "right_shoulder")
    f["ankle_to_hip_L"] = n("left_ankle", "left_hip")
    f["ankle_to_hip_R"] = n("right_ankle", "right_hip")
    f["ankle_spread"] = n("left_ankle", "right_ankle")
    f["wrist_spread"] = n("left_wrist", "right_wrist")
    f["wrist_height_L"] = (P("left_shoulder")[:, 1] - P("left_wrist")[:, 1]) / torso
    f["wrist_height_R"] = (P("right_shoulder")[:, 1] - P("right_wrist")[:, 1]) / torso
    return np.stack([f[k] for k in FEATURE_NAMES], axis=1).astype(np.float32)


def scale_for_model(feats):
    """Raw features -> model input (angles / 180, ratios clipped)."""
    x = np.array(feats, dtype=np.float32, copy=True)
    x[..., _ANGLE_COLS] /= ANGLE_SCALE
    ratio_cols = [i for i in range(N_FEATURES) if i not in _ANGLE_COLS]
    x[..., ratio_cols] = np.clip(x[..., ratio_cols], -4.0, 4.0)
    return x


def derived_signals(feat_vec):
    """Dict of named raw feature values + L/R averages (used by rules / rep counter)."""
    d = {n: float(feat_vec[i]) for i, n in enumerate(FEATURE_NAMES)}
    d["elbow_avg"] = (d["left_elbow_angle"] + d["right_elbow_angle"]) / 2
    d["knee_avg"] = (d["left_knee_angle"] + d["right_knee_angle"]) / 2
    d["hip_avg"] = (d["left_hip_angle"] + d["right_hip_angle"]) / 2
    d["shoulder_avg"] = (d["left_shoulder_angle"] + d["right_shoulder_angle"]) / 2
    d["wrist_height_avg"] = (d["wrist_height_L"] + d["wrist_height_R"]) / 2
    return d


# ----------------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------------
def make_windows(feats_scaled, window=WINDOW_SIZE, stride=WINDOW_STRIDE):
    """(T, F) -> (num_windows, window, F). Short clips are zero-padded (masked by the model)."""
    T = len(feats_scaled)
    if T < window:
        pad = np.zeros((window - T, feats_scaled.shape[1]), dtype=np.float32)
        return np.vstack([feats_scaled, pad])[None]
    return np.stack([feats_scaled[s:s + window] for s in range(0, T - window + 1, stride)])


# ----------------------------------------------------------------------------
# Name normalisation (dataset naming differs: "push-up", "push_up", ...)
# ----------------------------------------------------------------------------
_KEYWORDS = [   # (token prefix, canonical name) - first match wins
    ("jump", "jumping_jack"), ("jack", "jumping_jack"),
    ("pull", "pull_up"), ("chin", "pull_up"),
    ("push", "push_up"), ("sit", "situp"), ("crunch", "situp"),
    ("squat", "squat"), ("curl", "bicep_curl"), ("bicep", "bicep_curl"),
    ("tricep", "triceps_extension"), ("extension", "triceps_extension"),
    ("press", "shoulder_press"), ("row", "bent_over_row"),
    ("side", "side_bend"), ("bend", "side_bend"),
]


def _tokens(text):
    return "".join(ch if ch.isalnum() else " " for ch in str(text).lower()).split()


def canonical_exercise(text, fallback_to_text=True):
    """'Standing Dumbbell Side Bend' -> 'side_bend'. Token-prefix matching, so
    'compressed' does not match 'press'. Returns None (or the cleaned text) if unknown."""
    toks = _tokens(text)
    for key, name in _KEYWORDS:
        if any(t.startswith(key) for t in toks):
            return name
    return "_".join(toks) if (fallback_to_text and toks) else None


# Folder names used by the Mendeley multi-view dataset that carry no exercise word
# (abs = standing dumbbell side bend, back = bent-over row, shoulder = shoulder press).
_FOLDER_ALIASES = {"abs": "side_bend", "back": "bent_over_row", "shoulder": "shoulder_press"}
_VIEW_PREFIXES = ("front", "side", "diag", "oblique")


def _exercise_from_part(part):
    """Exercise named by ONE path component (file name or folder), or None.
    Camera-view words are ignored so 'side' (view) is never read as 'side bend' (exercise)."""
    import re
    toks = _tokens(part)
    if re.search(r"\bside ?bend", " ".join(toks)):          # a genuine 'side bend' / 'side_bend'
        return "side_bend"
    toks = [t for t in toks if not t.startswith(_VIEW_PREFIXES)]
    for t in toks:                                          # whole-token folder aliases (abs, back, shoulder)
        if t in _FOLDER_ALIASES:
            return _FOLDER_ALIASES[t]
    return canonical_exercise(" ".join(toks), fallback_to_text=False)


def parse_video_path(rel_path):
    """Parse a Mendeley video path (relative to the dataset root) into
    (subject, exercise, quality, view). Works on the file name AND the folder
    names, so any of the three folder layouts of the dataset is handled.
    Any field that cannot be found is returned as None."""
    import os
    import re
    parts = rel_path.replace("\\", "/").split("/")
    parts[-1] = os.path.splitext(parts[-1])[0]
    toks = [t for p in parts for t in _tokens(p)]
    flat = " ".join(toks)

    exercise = None
    for p in reversed(parts):                      # file name first, then parent folders
        exercise = _exercise_from_part(p)
        if exercise:
            break

    quality = None
    if any(t in ("bad", "incorrect", "wrong", "poor", "improper") or t.startswith("bad") for t in toks):
        quality = "bad"
    elif any(t in ("good", "correct", "proper") or t.startswith("good") for t in toks):
        quality = "good"

    view = None
    for key, name in (("front", "front"), ("side", "side"), ("diag", "diagonal"), ("oblique", "diagonal")):
        if any(t.startswith(key) for t in toks):
            view = name
            break
    # a real 'side bend' exercise name must not be mistaken for the 'side' camera view
    if exercise == "side_bend" and view == "side" and re.search(r"\bside ?bend", flat) \
            and not re.search(r"\bside (view|cam)|view side", flat):
        view = None

    m = re.search(r"\b(?:s|sub|subj|subject|p|person|user|participant)\s*0*(\d+)\b", flat)
    subject = f"S{int(m.group(1)):02d}" if m else None
    return subject, exercise, quality, view


# ----------------------------------------------------------------------------
# Rule-based layer: rep counting + biomechanical form checks
# ----------------------------------------------------------------------------
# These thresholds are STARTING POINTS calibrated on the original dataset's signal
# ranges. Tune them with real footage (see README -> "Tuning the rules").
#
# NOTE: low/high (rep detection) are deliberately more lenient than the form `checks`,
#       so a shallow rep is still COUNTED but then flagged ("Go deeper"). With equal limits
#       the check could never fail; tests/test_app.py makes sure that each one can.
# signal  : derived signal used to count reps
# mode    : "valley" = a rep is a dip below `low` followed by recovery above `high`
#           "peak"   = a rep is a rise above `high` followed by a drop below `low`
# checks  : evaluated once per rep on the values recorded DURING that rep
#           (feature, "min"|"max", "<="|">=", threshold, message shown when it FAILS)
EXERCISE_RULES = {
    "squat": dict(signal="knee_avg", mode="valley", low=110, high=150, checks=[
        ("knee_avg", "min", "<=", 100, "Go deeper - aim for thighs parallel to the floor"),
        ("trunk_incline", "max", "<=", 60, "Keep your chest up, you are leaning too far forward"),
    ]),
    "push_up": dict(signal="elbow_avg", mode="valley", low=115, high=140, checks=[
        ("elbow_avg", "min", "<=", 100, "Lower your chest further (bend elbows to ~90 degrees)"),
        ("body_line_angle", "min", ">=", 155, "Keep hips in line - do not sag or pike"),
    ]),
    "situp": dict(signal="hip_avg", mode="valley", low=85, high=120, checks=[
        ("hip_avg", "min", "<=", 70, "Come up higher - curl your torso toward your knees"),
    ]),
    "pull_up": dict(signal="elbow_avg", mode="valley", low=115, high=140, checks=[
        # Hanging with nearly straight arms needs no check: a rep only ends once the elbows pass `high`.
        ("elbow_avg", "min", "<=", 100, "Pull higher - chin over the bar"),
    ]),
    "jumping_jack": dict(signal="shoulder_avg", mode="peak", low=60, high=95, checks=[
        ("shoulder_avg", "max", ">=", 100, "Raise your arms higher overhead"),
    ]),
    "bicep_curl": dict(signal="elbow_avg", mode="valley", low=85, high=130, checks=[
        ("elbow_avg", "min", "<=", 70, "Curl all the way up"),
        ("shoulder_avg", "max", "<=", 40, "Keep your elbows pinned to your sides"),
        ("trunk_incline", "max", "<=", 20, "Do not swing your body - stay upright"),
    ]),
    "shoulder_press": dict(signal="elbow_avg", mode="peak", low=100, high=140, checks=[
        ("elbow_avg", "max", ">=", 155, "Press all the way up until arms are straight"),
        ("trunk_incline", "max", "<=", 20, "Do not lean back - brace your core"),
    ]),
    "triceps_extension": dict(signal="elbow_avg", mode="peak", low=80, high=135, checks=[
        ("elbow_avg", "max", ">=", 150, "Extend your arms fully overhead"),
    ]),
    "bent_over_row": dict(signal="elbow_avg", mode="valley", low=115, high=150, checks=[
        # Both arms together: the angle is the average, so a one-arm row looks like a shallow one.
        ("elbow_avg", "min", "<=", 100, "Pull the weight higher toward your torso"),
        ("trunk_incline", "min", ">=", 25, "Hinge forward at the hips - keep your back flat"),
    ]),
    "side_bend": dict(signal="trunk_incline", mode="peak", low=8, high=16, checks=[
        ("trunk_incline", "max", ">=", 18, "Bend further to the side"),
    ]),
}

_OPS = {"<=": lambda v, t: v <= t, ">=": lambda v, t: v >= t}


class RepTracker:
    """Counts reps from a smoothed signal and checks form once per rep."""

    def __init__(self, exercise):
        self.exercise = exercise
        self.rule = EXERCISE_RULES.get(exercise)
        self.reps = 0
        self.good_reps = 0
        self.last_feedback = []          # failed-check messages for the last rep
        self.last_rep_good = None
        self._ema = None
        self._extreme_hit = False        # reached the 'low' (valley) / 'high' (peak) zone
        self._stats = {}                 # per-rep running min/max of every feature

    @property
    def supported(self):
        return self.rule is not None

    def update(self, feat_vec, alpha=0.4):
        """Feed one raw feature vector. Returns True when a rep was just completed."""
        if not self.supported:
            return False
        sig = derived_signals(feat_vec)
        for k, v in sig.items():
            lo, hi = self._stats.get(k, (v, v))
            self._stats[k] = (min(lo, v), max(hi, v))
        raw = sig[self.rule["signal"]]
        self._ema = raw if self._ema is None else alpha * raw + (1 - alpha) * self._ema
        s, low, high = self._ema, self.rule["low"], self.rule["high"]
        if not self._extreme_hit and ((s > high) if self.rule["mode"] == "valley" else (s < low)):
            self._stats = {}             # resting: what happens between reps must not count against the next one

        if self.rule["mode"] == "valley":
            if s < low:
                self._extreme_hit = True
            elif s > high and self._extreme_hit:
                return self._finish_rep()
        else:  # peak
            if s > high:
                self._extreme_hit = True
            elif s < low and self._extreme_hit:
                return self._finish_rep()
        return False

    def _finish_rep(self):
        failed = []
        for feat, agg, op, thr, msg in self.rule["checks"]:
            lo, hi = self._stats[feat]
            value = lo if agg == "min" else hi
            if not _OPS[op](value, thr):
                failed.append(msg)
        self.reps += 1
        self.last_feedback = failed
        self.last_rep_good = len(failed) == 0
        self.good_reps += int(self.last_rep_good)
        self._extreme_hit = False
        self._stats = {}
        return True


# ----------------------------------------------------------------------------
# Pose backend: works with BOTH MediaPipe APIs
# ----------------------------------------------------------------------------
# Recent MediaPipe releases (>= ~0.10.2x) REMOVED the old `mp.solutions.pose` API and
# only ship the "Tasks" API (needs a .task model file, downloaded automatically
# once).  Older releases only have `mp.solutions`.  This wrapper hides the difference.
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_{v}/float16/1/pose_landmarker_{v}.task")
# Version 1 as downloaded on 25 December 2026. A different file would give the classifier other landmarks.
POSE_MODEL_SHA256 = {
    "lite": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    "full": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    "heavy": "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
}

POSE_CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
                    (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31),
                    (27, 31), (28, 30), (30, 32), (28, 32)]
_KEY_JOINTS = [IDX[n] for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip",
                                "left_knee", "right_knee")]


def ensure_pose_model(variant="full", cache_dir=None):
    """Download the BlazePose .task file once (variant: lite | full | heavy) and check that it is the known one."""
    import hashlib
    import os
    import urllib.request

    def is_known(file):
        with open(file, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest() == POSE_MODEL_SHA256[variant]
    cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "blazepose")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"pose_landmarker_{variant}.task")
    if not os.path.exists(path) or not is_known(path):
        url = POSE_MODEL_URL.format(v=variant)
        print(f"Downloading BlazePose model ({variant}) ...")
        part = f"{path}.{os.getpid()}.part"                      # two apps may start at the same time
        try:
            urllib.request.urlretrieve(url, part)
        except Exception as e:                                   # pragma: no cover
            raise RuntimeError(
                f"Could not download the BlazePose model from {url}\n"
                f"({e}). Download it manually and pass its path via model_path=.") from e
        if not is_known(part):
            os.remove(part)
            raise RuntimeError(f"The BlazePose model from {url} is not the file this app was tested with "
                               "(its SHA-256 differs), so it was deleted. Try again on another network.")
        os.replace(part, path)
    return path


class PoseBackend:
    """process(rgb_frame, timestamp_ms) -> None | dict(world=(33,3), image=(33,2), visibility=(33,))"""

    def __init__(self, model_path=None, variant="full", min_confidence=0.5):
        import mediapipe as mp
        self._mp = mp
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
        self._last_ts = -1
        if self.legacy:
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=False, model_complexity={"lite": 0, "full": 1, "heavy": 2}.get(variant, 1),
                min_detection_confidence=min_confidence, min_tracking_confidence=min_confidence)
        else:
            from mediapipe.tasks.python import BaseOptions, vision
            opts = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path or ensure_pose_model(variant)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=min_confidence,
                min_pose_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence)
            self._pose = vision.PoseLandmarker.create_from_options(opts)

    @staticmethod
    def _arrays(world_lms, image_lms):
        world = np.array([[l.x, l.y, l.z] for l in world_lms], dtype=np.float64)
        image = np.array([[l.x, l.y] for l in image_lms], dtype=np.float64)
        vis = np.array([getattr(l, "visibility", 1.0) or 0.0 for l in world_lms], dtype=np.float64)
        return dict(world=world, image=image, visibility=vis)

    def process(self, rgb, timestamp_ms):
        rgb = np.ascontiguousarray(rgb)
        if self.legacy:
            r = self._pose.process(rgb)
            if not r.pose_world_landmarks or not r.pose_landmarks:
                return None
            return self._arrays(r.pose_world_landmarks.landmark, r.pose_landmarks.landmark)
        ts = max(int(timestamp_ms), self._last_ts + 1)           # must be strictly increasing
        self._last_ts = ts
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        r = self._pose.detect_for_video(img, ts)
        if not r.pose_world_landmarks or not r.pose_landmarks:
            return None
        return self._arrays(r.pose_world_landmarks[0], r.pose_landmarks[0])

    def close(self):
        try:
            self._pose.close()
        except Exception:
            pass


def pose_is_usable(result, min_visibility=0.4):
    """True if the key body joints (shoulders, hips, knees) are reasonably visible."""
    return result is not None and float(result["visibility"][_KEY_JOINTS].mean()) >= min_visibility


# ----------------------------------------------------------------------------
# Video -> feature sequence (resampled to TARGET_FPS)
# ----------------------------------------------------------------------------
def extract_video_features(video_path, backend, target_fps=TARGET_FPS, max_gap_fill=5):
    """Run BlazePose over a video at `target_fps` and return raw features (T, N_FEATURES),
    or None if too few usable frames."""
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps < 1:
        fps = 30.0
    step, next_keep, idx = fps / target_fps, 0.0, 0
    poses, gap = [], 0
    while cap.grab():                                    # grab() is cheap (no decode/convert)
        if idx >= next_keep - 1e-9:
            ok, frame = cap.retrieve()
            next_keep += step
            if ok:
                res = backend.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(idx / fps * 1000))
                if pose_is_usable(res):
                    poses.append(res["world"])
                    gap = 0
                elif poses and gap < max_gap_fill:       # brief dropout: hold last pose
                    poses.append(poses[-1])
                    gap += 1
        idx += 1
    cap.release()
    if len(poses) < MIN_FRAMES:
        return None
    return features_from_xyz(np.stack(poses))
