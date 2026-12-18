
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from preprocessing import create_preprocessor


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "novagen_dataset.csv"
MODEL_PATH = ROOT / "models"
RESULTS_PATH = ROOT / "results"

MODEL_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Target"])
y = df["Target"]

if y.isnull().any():
    raise ValueError("Target contains missing values.")

if set(y.unique()) != {0, 1}:
    raise ValueError("Expected binary target values 0 and 1.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []
trained_models = {}

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessing", create_preprocessor()),
        ("classifier", classifier)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    print("Cross-validation F1 scores:", scores)
    print("Mean F1:", scores.mean())

    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Mean_CV_F1": scores.mean(),
        "Std_CV_F1": scores.std()
    })

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Mean_CV_F1",
    ascending=False
)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    RESULTS_PATH / "model_comparison.csv",
    index=False
)

best_model_name = comparison.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

joblib.dump(
    best_model,
    MODEL_PATH / "best_model.joblib"
)

X_test.to_csv(
    RESULTS_PATH / "X_test.csv",
    index=False
)

y_test.to_csv(
    RESULTS_PATH / "y_test.csv",
    index=False
)

print("\nModel training completed successfully!")
print("Best model saved in models/best_model.joblib")
