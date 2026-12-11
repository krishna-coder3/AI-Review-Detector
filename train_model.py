"""Train the review classifier and save model.pkl + vectorizer.pkl (+ metrics.json).

Real training (recommended):
    python train_model.py --data reviews.csv --text-col text --label-col label

UI-testing only (8 sentences, NOT a real fake-review detector):
    python train_model.py --demo
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

from services import clean_text   # same preprocessing as prediction time

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent   # outputs go next to app.py, whatever the current folder is

DEMO_DF = pd.DataFrame({
    "text": ["This product is amazing", "Worst product ever", "Very good quality",
             "Totally fake item", "I love this product", "Waste of money",
             "Highly recommended", "Not good at all"],
    "label": [1, 0, 1, 0, 1, 0, 1, 0],
})


def load_data(args) -> pd.DataFrame:
    if args.demo:
        print("WARNING: demo data = sentiment of 8 sentences. It does NOT detect fake reviews.")
        return DEMO_DF.rename(columns={"text": args.text_col, "label": args.label_col})
    df = pd.read_csv(args.data).dropna(subset=[args.text_col, args.label_col])
    df = df.drop_duplicates(subset=[args.text_col])
    if df[args.label_col].nunique() < 2:
        sys.exit("Dataset needs at least two classes.")
    return df


def build_pipeline():
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    return vec, clf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--demo", action="store_true", help="train on the tiny built-in sample")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out-model", default=str(HERE / "model.pkl"))
    ap.add_argument("--out-vectorizer", default=str(HERE / "vectorizer.pkl"))
    ap.add_argument("--out-metrics", default=str(HERE / "metrics.json"))
    args = ap.parse_args()
    if not args.demo and not args.data:
        ap.error("--data is required (or use --demo)")

    print("Starting training...")
    df = load_data(args)
    X = df[args.text_col].astype(str).map(clean_text)
    y = df[args.label_col]
    metrics = {"samples": int(len(df)), "class_counts": y.value_counts().astype(int).to_dict()}

    vec, clf = build_pipeline()
    if args.demo or len(df) < 100:
        print("Too little data for a meaningful evaluation - training on everything.")
        X_fit, y_fit = X, y
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
        cv = cross_val_score(make_pipeline(*build_pipeline()), X_tr, y_tr, cv=5, scoring="f1_macro")
        print(f"5-fold CV macro-F1: {cv.mean():.3f} (+/- {cv.std():.3f})")
        vec, clf = build_pipeline()
        clf.fit(vec.fit_transform(X_tr), y_tr)
        pred = clf.predict(vec.transform(X_te))
        metrics.update(
            test_accuracy=round(accuracy_score(y_te, pred), 4),
            cv_f1_macro_mean=round(float(cv.mean()), 4),
            classes=[str(c) for c in clf.classes_],
            confusion_matrix=confusion_matrix(y_te, pred, labels=clf.classes_).tolist(),
            report=classification_report(y_te, pred, output_dict=True, zero_division=0))
        print(f"Test accuracy: {metrics['test_accuracy']}")
        print(classification_report(y_te, pred, zero_division=0))
        print("Confusion matrix (rows=true, cols=pred):", metrics["confusion_matrix"])
        X_fit, y_fit = X, y   # final model uses all data

    clf.fit(vec.fit_transform(X_fit), y_fit)
    metrics["classes"] = [str(c) for c in clf.classes_]
    print("Classes:", metrics["classes"], "(app treats 0/fake/CG/spam as the FAKE class)")

    with open(args.out_model, "wb") as f:
        pickle.dump(clf, f)
    with open(args.out_vectorizer, "wb") as f:
        pickle.dump(vec, f)
    with open(args.out_metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved {args.out_model}, {args.out_vectorizer}, {args.out_metrics}")


if __name__ == "__main__":
    main()
