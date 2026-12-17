# Emotion-Enhanced Sign Language to Speech

Two real-time webcam tools built toward one goal: turn hand signs into speech, and read the signer's facial emotion so the spoken output can eventually carry it.

- **Hand_To_Speech** tracks one hand, classifies the sign and speaks it aloud.
- **Emotion_Detection_CNN** finds faces and classifies the expression into one of 7 emotions.

Today they run as two separate scripts. Feeding the detected emotion into the speech output is the next step and isn't built yet.

## How it works

**Hand to speech** (`Hand_To_Speech/app.py`)

1. MediaPipe Hands finds 21 keypoints on the hand in each frame.
2. The keypoints are made relative to the wrist and normalised, so the classifier sees hand shape rather than position or size.
3. A small keypoint classifier (TFLite) labels the hand sign. A second classifier looks at the last 16 positions of the index fingertip to label moving finger gestures.
4. The label is drawn on the frame and spoken with `pyttsx3`, which works offline.

**Emotion detection** (`Emotion_Detection_CNN/main.py`)

1. An OpenCV Haar cascade finds faces.
2. Each face is cropped, converted to grayscale and resized to 48×48.
3. A Keras CNN, trained in `emotion-classification-cnn-using-keras.ipynb`, predicts one of: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.

## Run it

```bash
pip install mediapipe opencv-python numpy pyttsx3 tensorflow
```

Hand to speech:

```bash
cd Hand_To_Speech
python app.py --device 0 --width 960 --height 540
```

| Key | Action |
|---|---|
| `Esc` | Quit |
| `k` | Record hand-sign training samples (then press `0`–`9` for the label) |
| `h` | Record finger-gesture training samples (then `0`–`9`) |
| `n` | Back to normal mode |

Emotion detection:

```bash
cd Emotion_Detection_CNN
python main.py
```

`main.py` currently loads the cascade and model from absolute Windows paths. Change them to `haarcascade_frontalface_default.xml` and `model.h5` to run it from this folder.

## Retraining

- Hand signs: record samples with `k`, then run `Hand_To_Speech/keypoint_classification.ipynb`.
- Finger gestures: record samples with `h`, then run `Hand_To_Speech/point_history_classification.ipynb`.
- Emotions: `Emotion_Detection_CNN/emotion-classification-cnn-using-keras.ipynb`.

## Layout

```
Hand_To_Speech/
  app.py                          webcam loop, keypoint preprocessing, speech
  model/keypoint_classifier/      hand-sign model and labels
  model/point_history_classifier/ finger-gesture model and labels
  utils/                          FPS counter
  *.ipynb                         training notebooks
Emotion_Detection_CNN/
  main.py                         webcam emotion detector
  model.h5                        trained CNN
  emotion-classification-cnn-using-keras.ipynb
```

## Known issues

- Speech runs inside the video loop, so the feed pauses while a word is spoken, and a held sign is spoken again on every frame. Speaking only when the label changes, on a separate thread, would fix both.
- `--min_tracking_confidence` is parsed as an integer, so passing a value like `0.6` fails.

## Credits

The hand tracking, keypoint preprocessing, gesture classifiers and training notebooks in `Hand_To_Speech` are adapted from Kazuhito Takahashi's [hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe), licensed under Apache 2.0. This project adds spoken output to it and pairs it with a separate facial emotion detector. Hand landmarks come from Google's [MediaPipe](https://github.com/google-ai-edge/mediapipe).
