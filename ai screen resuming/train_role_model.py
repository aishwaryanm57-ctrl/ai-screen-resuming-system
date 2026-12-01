"""Trains the job role classifier.

Usage:
    python train_role_model.py                      (uses UpdatedResumeDataSet.csv)
    python train_role_model.py path\\to\\dataset.csv

The CSV needs two columns: Category (the job role) and Resume (the text).
The Kaggle "Resume Dataset" (UpdatedResumeDataSet.csv) has exactly these.

Output:
    role_model.joblib      the trained model used by the app
    confusion_matrix.png   for your report (needs matplotlib, optional)
    The accuracy and the per-role report are printed in the terminal.
"""

import csv
import os
import sys

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from role_model import MODEL_PATH, clean_text

HERE = os.path.dirname(os.path.abspath(__file__))
csv.field_size_limit(10 ** 8)


def read_dataset(path):
    for encoding in ("utf-8", "latin-1"):
        try:
            with open(path, newline="", encoding=encoding) as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue
    else:
        sys.exit("Could not read the CSV file.")

    if not rows:
        sys.exit("The CSV file is empty.")

    lookup = {k.strip().lower(): k for k in rows[0].keys()}

    if "category" not in lookup or "resume" not in lookup:
        sys.exit("The CSV must have the columns: Category, Resume")

    texts, labels = [], []

    for row in rows:
        text = clean_text(row[lookup["resume"]])
        label = (row[lookup["category"]] or "").strip()

        if text and label:
            texts.append(text)
            labels.append(label)

    return texts, labels


def build_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2),
            sublinear_tf=True, min_df=2, max_features=30000
        )),
        ("clf", LogisticRegression(max_iter=2000, C=10))
    ])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "UpdatedResumeDataSet.csv"
    )

    if not os.path.exists(path):
        sys.exit(
            "Dataset not found: %s\nDownload the Kaggle 'Resume Dataset' "
            "(UpdatedResumeDataSet.csv) and put it in this folder." % path
        )

    texts, labels = read_dataset(path)
    print("Resumes: %d   Job roles: %d" % (len(texts), len(set(labels))))

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
    except ValueError:      # a role with too few resumes
        x_train, x_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )

    model = build_model()
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)

    print("\nTest accuracy: %.2f%%\n" % (accuracy_score(y_test, predicted) * 100))
    print(classification_report(y_test, predicted, zero_division=0))

    # Confusion matrix picture for the report (optional)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        roles = sorted(set(labels))
        matrix = confusion_matrix(y_test, predicted, labels=roles)
        size = max(6, len(roles) * 0.45)
        fig, ax = plt.subplots(figsize=(size, size))
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(roles)))
        ax.set_yticks(range(len(roles)))
        ax.set_xticklabels(roles, rotation=90, fontsize=7)
        ax.set_yticklabels(roles, fontsize=7)
        ax.set_xlabel("Predicted role")
        ax.set_ylabel("Actual role")
        ax.set_title("Confusion matrix")
        fig.tight_layout()
        out = os.path.join(HERE, "confusion_matrix.png")
        fig.savefig(out, dpi=150)
        print("Saved", out)
    except Exception:
        print("(matplotlib not available: confusion matrix picture skipped)")

    # The saved model is trained on ALL resumes
    final = build_model()
    final.fit(texts, labels)
    joblib.dump(final, MODEL_PATH)
    print("Saved model:", MODEL_PATH)


if __name__ == "__main__":
    main()
