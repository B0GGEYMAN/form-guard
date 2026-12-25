# Form Guard: Real-Time Exercise Recognition and Form Coaching

A webcam exercise coach. BlazePose finds the body in each frame, 18 features describe the pose, and an LSTM recognises which of 10 exercises is being done. The live app counts repetitions and speaks corrections based on form rules.

This is a team project.

> **Not complete yet.** This repository holds the training notebook with its results. The notebook imports `core.py` (feature code), and the live app is `realtime_app.py`. Neither file has been added yet, so nothing here runs without them.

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

1. In Google Drive, create `MyDrive/exercise_project/` and put in it `core.py`, `realtime_app.py`, `landmarks.csv`, `labels.csv` and the extracted Mendeley dataset. Keep the dataset folder's own name, because the notebook looks for a folder that starts with `A Multi-View Raw Video Dataset`.
2. Open `form_guard_training.ipynb` in Colab and choose a GPU runtime.
3. Change settings in section 2 only, for example `MAX_VIDEOS = 30` for a quick test.
4. Choose *Run all*. If `core.py` or `realtime_app.py` is not in Drive, section 2 asks for it.

Reading poses from the videos is the slow part. The results are saved to Drive, so a disconnected session can carry on where it stopped.

Each `POSE_VARIANT` has its own folder of saved poses. If `core.py` changes, section 5 stops and tells you which folder to delete, so old and new features are never mixed. It cannot check a folder made before this rule was added. It assumes that folder matches the `core.py` in use the first time you run it.

A video that cannot be read, or in which no pose is found, is left out of that run and tried again on the next one.

## Run the live app

Section 11 of the notebook creates `exercise_coach.zip` with the trained models and both Python files. Unzip it on a computer with a webcam and Python 3.10 to 3.12:

```bash
pip install mediapipe opencv-python numpy tensorflow
python realtime_app.py --models_dir .
```

Add `--video clip.mp4` to try it on a recording.

## Limits

- Scores are per 2-second window, not per workout, and come from recorded clips, not live webcam use.
- They come from one split of the data with one random seed.
- This is not medical or training advice.

## Data credit

Duddela Sai Prashanth, Priya Kamath, Rakshith Bhandary, S Ashlesh Pai, Pratham PN, Advith P and Abhishek Mashetty (2026). *A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels.* Mendeley Data. <https://doi.org/10.17632/kgbb3yn47p>. Licensed under CC BY 4.0.
