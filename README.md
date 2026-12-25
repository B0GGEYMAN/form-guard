# Form Guard: Real-Time Exercise Recognition and Form Coaching

A webcam exercise coach. BlazePose finds the body in each frame, 18 features describe the pose, and an LSTM recognises which of 10 exercises is being done. The live app counts repetitions and speaks corrections based on form rules.

This is a team project.

| File | What it does |
|---|---|
| `form_guard_training.ipynb` | Trains the two models in Google Colab. Holds the results of the last run. |
| `core.py` | Turns pose landmarks into features, counts reps and checks form. Used by the notebook and the app, so both see the same features. |
| `realtime_app.py` | The live app: webcam or video in, picture with reps and spoken corrections out. |
| `extras.py` | Smoothing, calibration, voice cues during a rep, and the session log. |

> **The trained models are not in this repository.** Train them with the notebook first, or use the `exercise_coach.zip` it makes. Without them the app only tells you that they are missing. Load only models that you or your team trained: a model file from somebody else can contain harmful code.

## How it works

1. **Pose:** MediaPipe BlazePose (heavy) finds 3D body landmarks.
2. **Features:** 18 values per frame, at 15 frames per second.
3. **Windows:** 30 frames, about 2 seconds of movement.
4. **Exercise model:** two LSTM layers (96 and 48 units), then a softmax over 10 exercises.
5. **Form model:** the same encoder plus the known exercise, trained to tell good form from bad.

## Data

| Source | Clips | Used for |
|---|---|---|
| [A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels](https://doi.org/10.17632/kgbb3yn47p) (Mendeley Data, CC BY 4.0) | 1,042 videos | exercise and form |
| `landmarks.csv` and `labels.csv`, pose landmarks for five exercises | 444 | exercise only |

Together they give 89,548 windows: 51,045 for training, 14,752 for validation and 23,751 for testing. The split is by person for the Mendeley videos and by clip for the second set, so no person or clip appears in two parts. The data itself is not in this repository.

## Results

### Which exercise

93% accuracy and 0.88 macro F1 on the test windows.

| Exercise | F1 | Test windows |
|---|---|---|
| Push-up | 0.98 | 2,315 |
| Bent-over row | 0.97 | 2,978 |
| Squat | 0.97 | 3,527 |
| Bicep curl | 0.93 | 3,680 |
| Side bend | 0.92 | 3,550 |
| Triceps extension | 0.91 | 3,513 |
| Shoulder press | 0.89 | 3,443 |
| Jumping jack | 0.82 | 288 |
| Pull-up | 0.76 | 299 |
| Sit-up | 0.61 | 158 |

The three weakest exercises appear only in the smaller dataset, so they have the least training data. The most common mix-ups are shoulder press with triceps extension, and side bend with bicep curl.

### Good or bad form

60% accuracy, where always giving the more common answer would score 51%. That is too weak to rely on for feedback. Training accuracy kept rising while validation loss got worse, so the model memorised the people it saw instead of learning form that carries over to new ones.

## Run the training

The notebook is written for Google Colab with a GPU.

1. In Google Drive, create `MyDrive/exercise_project/` and put in it `core.py`, `realtime_app.py`, `extras.py`, `landmarks.csv`, `labels.csv` and the extracted Mendeley dataset. Keep the dataset folder's own name, because the notebook looks for a folder that starts with `A Multi-View Raw Video Dataset`.
2. Open `form_guard_training.ipynb` in Colab and choose a GPU runtime.
3. Change settings in section 2 only.
4. Choose *Run all*. If one of the three Python files is not in Drive, section 2 asks for it.

Reading poses from the videos is the slow part. The results are saved to Drive, so a disconnected session can carry on where it stopped.

Each `POSE_VARIANT` has its own folder of saved poses. If `core.py` changes, section 5 stops and tells you which folder to delete, so old and new features are not mixed. It cannot check a folder made before this rule was added. It assumes that folder matches the `core.py` in use the first time you run it.

A video that cannot be read, or in which no pose is found, is left out of that run and tried again on the next one.

The saved outputs come from a run made before the latest code fixes. At the default settings those fixes do not change the features, the split or the models. The split check at the end of section 7 is new, so it has no output yet.

## Run the live app

Section 11 of the notebook creates `exercise_coach.zip` with the trained models and the three Python files. Unzip it on a computer with a webcam and Python 3.10 to 3.12:

```bash
pip install mediapipe opencv-python numpy tensorflow "keras>=3.12.3,!=3.13.*,!=3.14.*" pyttsx3
python realtime_app.py --models_dir .
```

1. **Calibrate.** Stand straight with your whole body in the picture and hold still for about 3 seconds. This measures your normal posture, so that a tilted camera is not taken for leaning. It gives up after 30 seconds and uses the standard limits.
2. **Exercise.** The app recognises sit-ups, push-ups, pull-ups and squats. It counts reps, speaks a correction during or after a rep, and shows the same on screen.
3. **Stop** with `q`. A summary is printed and saved in `sessions/` as JSON and CSV.

Other keys: `r` sets the rep counter to zero, `c` calibrates again.

| Option | Effect |
|---|---|
| `--video clip.mp4` | Analyse a recording. It is not calibrated. |
| `--save out.mp4` | Save the video with the overlay |
| `--exercises all` | Recognise all 10 exercises, or give a list such as `squat,push_up` |
| `--pose_variant full` | A faster pose model for slow computers. The exercise model was trained with `heavy`, so expect more mistakes. |
| `--no_sound`, `--no_calibrate`, `--no_log` | Turn a part off |

`python realtime_app.py --help` lists the rest.

### Tuning the rules

Rep counting and form checks are fixed rules on joint angles, in `EXERCISE_RULES` in `core.py`. `low` and `high` decide what counts as a rep. The `checks` decide whether it was a good one. The angles are starting points and were not measured against a trainer's judgement.

A rep counts a little before it is good enough, so that a shallow one is counted and then corrected. If you change a value, keep that gap: a check that asks for no more than `low` or `high` can never fail. The tests catch this. It also means that a half movement counts, such as letting almost straight arms hang between two sets of presses. Use recordings of real reps to choose better values.

A pull-up only counts once the arms are nearly straight again (140 degrees), so there is no separate tip for that. Bent-over rows are meant for both arms at once, because the rules use the average of the two elbows.

## Tests

```bash
pip install -r requirements.txt pytest
python -m pytest tests
```

They run the app on a moving stick figure and check that it works with models built by the notebook's own code. They do not measure how well it recognises real people.

## Limits

- Scores are per 2-second window, not per workout, and come from recorded clips, not live webcam use.
- The first rep of an exercise is often not counted, because the app needs about 2 seconds of movement to recognise it.
- The exercise model expects 15 frames per second. On a computer that manages fewer, its 30 frames cover a longer time than in training. The current rate is shown at the top right.
- Windows from one clip are very alike, so 23,751 test windows count as far fewer separate examples. Next step: take a majority vote over each clip and score the clips.
- The scores come from one split of the data with one random seed. The split is random by person or clip and does not balance the exercises. Next step: use `StratifiedGroupKFold` from scikit-learn and train again.
- Frames with missing pose values are dropped and the rest are joined, so a window can cover more than 2 seconds. Next step: cut windows only inside unbroken runs of frames and train again.
- The saved run did not record its package versions, and `requirements.txt` does not fix them. Next step: note the versions the next time the notebook is run.
- This is not medical or training advice.

## Data credit

Duddela Sai Prashanth, Priya Kamath, Rakshith Bhandary, S Ashlesh Pai, Pratham PN, Advith P and Abhishek Mashetty (2026). *A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels.* Mendeley Data. <https://doi.org/10.17632/kgbb3yn47p>. Licensed under CC BY 4.0.
