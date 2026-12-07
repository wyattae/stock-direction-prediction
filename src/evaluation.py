import pandas as pd
import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.dummy import DummyClassifier

def save_model_results(y_test, y_pred, metrics, model_name):
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "Model": model_name,
        "Metrics": metrics,
        "Confusion Matrix": confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).tolist(),
        "Test Samples": len(y_test)
    }

    filename = model_name.lower().replace(" ", "_").replace("-", "_")

    filepath = results_dir / f"{filename}.json"

    with filepath.open("w") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {filepath}")

def evaluate_model(y_test, y_pred, model_name="Model"):
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0)
    }

    print(f"\n{model_name} Evaluation")
    print("-" * 40)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nPredicted Class Distribution:")
    print(pd.Series(y_pred).value_counts(normalize=True).sort_index())

    save_model_results(y_test, y_pred, metrics, model_name)

    return metrics


def evaluate_baseline(X_train, X_test, y_train, y_test):
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    return evaluate_model(
        y_test,
        baseline_predictions,
        model_name="Majority-Class Baseline"
    )