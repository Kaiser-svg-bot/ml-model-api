from __future__ import annotations

from pathlib import Path
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score, train_test_split

# Resolve path relative to project root: ml-model-api/artifacts/iris_model.joblib
ARTIFACT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "iris_model.joblib"


def train_and_save() -> None:
    """Train Iris RandomForest classifier, evaluate it, and save bundle to disk."""
    iris = load_iris(as_frame=True)
    df = iris.frame

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)

    y_preds = clf.predict(X_test)
    cv_acc = cross_val_score(clf, X, y, cv=5).mean()

    print("5-Fold CV Accuracy:", round(cv_acc, 4))
    print("\nTest Classification Report:\n")
    print(classification_report(y_test, y_preds, target_names=iris.target_names))

    # Bundle the model with its exact feature & target metadata
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": clf,
        "feature_names": list(X.columns),
        "target_names": list(iris.target_names),
    }
    joblib.dump(bundle, ARTIFACT_PATH)
    print(f"Saved model bundle to: {ARTIFACT_PATH}")


if __name__ == "__main__":
    train_and_save()