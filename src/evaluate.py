import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.joblib"
RESULTS_PATH = ROOT / "results"

model = joblib.load(MODEL_PATH)

X_test = pd.read_csv(RESULTS_PATH / "X_test.csv")

y_test = pd.read_csv(
    RESULTS_PATH / "y_test.csv"
).squeeze("columns")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, y_probability
)

print("\nMODEL EVALUATION RESULTS")

print("-----------------------------")

print("Accuracy:", round(accuracy, 4))

print("Precision:", round(precision, 4))

print("Recall:", round(recall, 4))

print("F1 Score:", round(f1, 4))

print("ROC-AUC:", round(roc_auc, 4))

print("\nClassification Report:")

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)

with open(
    RESULTS_PATH / "evaluation_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("MODEL EVALUATION RESULTS\n\n")

    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n")
    file.write(f"ROC-AUC: {roc_auc:.4f}\n\n")

    file.write("Classification Report:\n")
    file.write(report)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Class 0", "Class 1"],
    cmap="Blues"
)

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "confusion_matrix.png"
)

plt.show()

RocCurveDisplay.from_predictions(
    y_test,
    y_probability
)

plt.title("ROC Curve")

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "roc_curve.png"
)

plt.show()


print("\nEvaluation completed successfully!")