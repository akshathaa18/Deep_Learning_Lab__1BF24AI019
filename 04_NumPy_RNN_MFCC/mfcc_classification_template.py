# MFCC feature extraction template for an audio dataset.
# Expected folder structure:
# audio_data/
#   0/*.wav
#   1/*.wav
#   ...
#   9/*.wav
import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

DATA_DIR = "audio_data"
features, labels = [], []

for label_name in sorted(os.listdir(DATA_DIR)):
    class_dir = os.path.join(DATA_DIR, label_name)
    if not os.path.isdir(class_dir):
        continue
    for filename in os.listdir(class_dir):
        if filename.lower().endswith(".wav"):
            path = os.path.join(class_dir, filename)
            audio, sr = librosa.load(path, sr=16000)
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            features.append(np.mean(mfcc, axis=1))
            labels.append(label_name)

if not features:
    raise RuntimeError("No WAV files found. Add audio files under audio_data/<class>/.")

X = np.asarray(features)
y = np.asarray(labels)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))
