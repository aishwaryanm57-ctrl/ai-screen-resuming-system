"""Job role prediction (machine learning).

Uses a model trained by train_role_model.py (TF-IDF + Logistic Regression).
If the trained file role_model.joblib does not exist, or scikit-learn cannot
be loaded, predict_roles() returns an empty list and the app works as before.
"""

import os
import re

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "role_model.joblib"
)

_model = None
_tried = False


def clean_text(text):
    """Same cleaning is used for training and for prediction."""
    text = (text or "").lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\[[a-z ]+\]", " ", text)          # [NAME], [EMAIL] ...
    text = re.sub(r"[^a-z+#\s]", " ", text)
    return " ".join(text.split())


def load_role_model():
    global _model, _tried

    if _tried:
        return _model

    _tried = True

    if not os.path.exists(MODEL_PATH):
        return None

    try:
        import joblib
        _model = joblib.load(MODEL_PATH)
    except Exception:
        _model = None

    return _model


def predict_roles(text, top=3):
    """Returns [{"role": "Data Science", "confidence": 71.4}, ...]
    or [] when no trained model is available."""

    model = load_role_model()

    if model is None or not (text or "").strip():
        return []

    try:
        probabilities = model.predict_proba([clean_text(text)])[0]
        classes = model.classes_
    except Exception:
        return []

    ranked = sorted(zip(classes, probabilities), key=lambda x: x[1], reverse=True)

    return [
        {"role": str(role), "confidence": round(float(p) * 100, 1)}
        for role, p in ranked[:top]
    ]
