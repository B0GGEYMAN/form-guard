"""The real TensorFlow and MediaPipe with untrained models: do the notebook, the models and the app fit together?

This says nothing about accuracy. It is skipped where the libraries are not installed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import core
import realtime_app as app

NOTEBOOK = json.loads((ROOT / "form_guard_training.ipynb").read_text("utf-8"))
SOURCES = ["".join(cell["source"]) for cell in NOTEBOOK["cells"] if cell["cell_type"] == "code"]
EXERCISES = sorted(core.EXERCISE_RULES)
FORM_EXERCISES = [e for e in EXERCISES if e not in ("jumping_jack", "pull_up", "situp")]


def test_every_bundle_holds_all_files_of_the_app():
    bundles = [s for s in SOURCES if "make_archive" in s]
    assert bundles
    for source in bundles:
        assert '("core.py", "realtime_app.py", "extras.py")' in source


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    pytest.importorskip("tensorflow")
    cell = {"core": core, "SEED": 42, "np": np}
    exec(next(s for s in SOURCES if "def build_exercise_model" in s), cell)
    folder = tmp_path_factory.mktemp("models")
    cell["build_exercise_model"](len(EXERCISES)).save(folder / "exercise_classifier.keras")
    cell["build_quality_model"](len(FORM_EXERCISES)).save(folder / "form_quality_classifier.keras")
    (folder / "model_meta.json").write_text(json.dumps(dict(
        target_fps=core.TARGET_FPS, window_size=core.WINDOW_SIZE, exercise_classes=EXERCISES,
        quality_classes=["bad", "good"], quality_exercises=FORM_EXERCISES)))
    return folder


def test_app_reads_the_models_that_the_notebook_builds(models):
    window = np.random.default_rng(0).random((core.WINDOW_SIZE, core.N_FEATURES), np.float32)
    predictor = app.Predictor(models, allowed={"squat", "push_up"}, use_form_model=True)
    predictor.MIN_MASS = 0.0
    probabilities = predictor.exercise_probs(window)
    assert probabilities.sum() == pytest.approx(1)
    assert {EXERCISES[i] for i in np.flatnonzero(probabilities)} == {"squat", "push_up"}
    assert 0 <= predictor.good_prob(window, "squat") <= 1
    assert predictor.good_prob(window, "situp") is None  # the form data has no sit-ups


def test_app_runs_with_the_real_pose_model(models, monkeypatch, tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    clip = tmp_path / "empty_room.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(30):
        writer.write(np.full((240, 320, 3), 90, np.uint8))
    writer.release()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["realtime_app.py", "--models_dir", str(models), "--video", str(clip),
                                      "--pose_variant", "lite", "--form_model", "--no_display", "--no_sound"])
    app.main()
    assert "exercise=None reps=0" in capsys.readouterr().out
