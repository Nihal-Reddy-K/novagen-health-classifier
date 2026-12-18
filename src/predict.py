
import pandas as pd
import joblib

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.joblib"

NUMERIC_FEATURES = [
    "Age",
    "BMI",
    "Blood_Pressure",
    "Cholesterol",
    "Glucose_Level",
    "Heart_Rate",
    "Sleep_Hours",
    "Exercise_Hours",
    "Water_Intake",
    "Stress_Level"
]

CATEGORICAL_FEATURES = [
    "Smoking",
    "Alcohol",
    "Diet",
    "MentalHealth",
    "PhysicalActivity",
    "MedicalHistory",
    "Allergies",
    "Diet_Type__Vegan",
    "Diet_Type__Vegetarian",
    "Blood_Group_AB",
    "Blood_Group_B",
    "Blood_Group_O"
]

REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def main():

    if not MODEL_PATH.exists():
        print("Trained model not found. Run train.py first.")
        return

    model = joblib.load(MODEL_PATH)

    file_path = input("Enter the CSV file path: ").strip().strip('"')

    if not Path(file_path).is_file():
        print("File not found. Please check the path.")
        return

    try:
        data = pd.read_csv(file_path)

        missing_columns = [
            column for column in REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing_columns:
            print("Missing required columns:")
            print(missing_columns)
            return

        data = data[REQUIRED_COLUMNS]

        predictions = model.predict(data)

        probabilities = model.predict_proba(data)[:, 1]

        results = data.copy()

        results["Predicted_Target"] = predictions
        results["Probability_Class_1"] = probabilities

        output_path = Path(file_path).with_name(
            Path(file_path).stem + "_predictions.csv"
        )

        results.to_csv(output_path, index=False)

        print("\nPrediction Results:")
        print(results[[
            "Predicted_Target",
            "Probability_Class_1"
        ]].to_string(index=False))

        print(f"\nPredictions saved to: {output_path}")

    except Exception as error:
        print("An error occurred:", error)


if __name__ == "__main__":
    main()
