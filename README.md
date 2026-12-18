# NovaGen Health Classification

## Project Overview

This project uses supervised machine learning to classify individuals based on their health-related attributes.

The objective is to predict the encoded health outcome using numerical and categorical features.

## Dataset

The dataset contains 9,549 records and 23 columns.

Features include:

- Age
- BMI
- Blood Pressure
- Cholesterol
- Glucose Level
- Heart Rate
- Sleep Hours
- Exercise Hours
- Water Intake
- Stress Level
- Smoking
- Alcohol
- Diet
- Mental Health
- Physical Activity
- Medical History
- Allergies
- Diet Type
- Blood Group

Target: Target

## Machine Learning Algorithms

Three classification algorithms are compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest

## Methodology

1. Data loading
2. Exploratory Data Analysis
3. Data preprocessing
4. Feature encoding
5. Feature scaling
6. Train-test splitting
7. Model training
8. Cross-validation
9. Model evaluation
10. Prediction

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt


## Making Predictions on New Data

The project allows users to upload their own CSV file and generate predictions using the trained machine learning model.

### Steps

1. Train the model first:

```bash
python src/train.py
```

2. Run the prediction script:

```bash
python src/predict.py
```

3. Enter the path of your CSV file when prompted:

```text
Enter the CSV file path: C:/Users/YourName/Desktop/new_data.csv
```

4. The program loads the CSV, validates the required columns, and generates predictions.

### Input Requirements

The input CSV must contain all 22 feature columns used during training.

The CSV must not contain the Target column.

### Output

The program automatically generates a new CSV file alongside the input file.

For example:

```text
new_data.csv
new_data_predictions.csv
```

The output contains:

- Original input features
- Predicted_Target
- Probability_Class_1

`Predicted_Target` represents the predicted encoded class (0 or 1).

`Probability_Class_1` represents the model's estimated probability of class 1.

The meanings of target classes 0 and 1 must be confirmed with the dataset provider before assigning health labels.

