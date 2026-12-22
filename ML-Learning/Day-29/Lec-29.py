# Day 29 – Machine Learning Pipelines A–Z
# Python Practice Code

# Install required libraries:
# pip install pandas numpy scikit-learn seaborn matplotlib joblib

# --------------------------------------------------
# 1. IMPORT LIBRARIES
# --------------------------------------------------

import pandas as pd
import seaborn as sns
import joblib

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from sklearn import set_config


# --------------------------------------------------
# 2. LOAD TITANIC DATASET
# --------------------------------------------------

# Load the Titanic dataset from Seaborn.
# Internet may be required the first time.

df = sns.load_dataset("titanic")

print("First five rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())


# --------------------------------------------------
# 3. SELECT USEFUL COLUMNS
# --------------------------------------------------

# Select input columns.
# We are not using every column in this example.

columns = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked"
]

X = df[columns]

# Target column
y = df["survived"]

print("\nInput data:")
print(X.head())

print("\nTarget data:")
print(y.head())


# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

# Split data before fitting preprocessing steps.
# stratify keeps the target class proportions similar.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# --------------------------------------------------
# 5. SELECT NUMERICAL AND CATEGORICAL COLUMNS
# --------------------------------------------------

numerical_columns = [
    "pclass",
    "age",
    "sibsp",
    "parch",
    "fare"
]

categorical_columns = [
    "sex",
    "embarked"
]


# --------------------------------------------------
# 6. CREATE NUMERICAL PIPELINE
# --------------------------------------------------

# Step 1: Fill missing values with the median.
# Step 2: Scale numerical values.

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# --------------------------------------------------
# 7. CREATE CATEGORICAL PIPELINE
# --------------------------------------------------

# Step 1: Fill missing values with the most common value.
# Step 2: Convert categories into numerical columns.

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore")
    )
])


# --------------------------------------------------
# 8. CREATE COLUMN TRANSFORMER
# --------------------------------------------------

# Apply different pipelines to different columns.

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_columns
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_columns
        )
    ],
    remainder="drop"
)


# --------------------------------------------------
# 9. CREATE COMPLETE MACHINE LEARNING PIPELINE
# --------------------------------------------------

# Preprocessing happens first.
# Logistic Regression trains after preprocessing.

model_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])


# --------------------------------------------------
# 10. TRAIN THE PIPELINE
# --------------------------------------------------

# This one command performs all preprocessing
# and trains the machine learning model.

model_pipeline.fit(X_train, y_train)

print("\nPipeline training completed!")


# --------------------------------------------------
# 11. MAKE PREDICTIONS
# --------------------------------------------------

# The pipeline automatically preprocesses test data.

y_pred = model_pipeline.predict(X_test)

print("\nPredictions:")
print(y_pred[:10])


# --------------------------------------------------
# 12. CHECK MODEL PERFORMANCE
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# --------------------------------------------------
# 13. CROSS-VALIDATION
# --------------------------------------------------

# Test the complete pipeline using five folds.
# Preprocessing is fitted separately inside each fold.

scores = cross_val_score(
    model_pipeline,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nCross-validation scores:")
print(scores)

print("Average CV accuracy:", scores.mean())


# --------------------------------------------------
# 14. HYPERPARAMETER TUNING
# --------------------------------------------------

# Try different values for Logistic Regression's C.
# The model step is named "model".
# Therefore, we use model__C.

parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

grid_search = GridSearchCV(
    model_pipeline,
    parameters,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation Score:")
print(grid_search.best_score_)

best_pipeline = grid_search.best_estimator_


# --------------------------------------------------
# 15. TEST THE BEST PIPELINE
# --------------------------------------------------

best_predictions = best_pipeline.predict(X_test)

best_accuracy = accuracy_score(
    y_test,
    best_predictions
)

print("\nBest Pipeline Accuracy:", best_accuracy)


# --------------------------------------------------
# 16. VISUALIZE THE PIPELINE
# --------------------------------------------------

# This display works in Jupyter Notebook.

set_config(display="diagram")

print("\nPipeline steps:")
print(best_pipeline)


# In Jupyter Notebook, run this as the final line
# in a cell to see the visual diagram:
#
# best_pipeline


# --------------------------------------------------
# 17. SAVE THE COMPLETE PIPELINE
# --------------------------------------------------

# Save preprocessing and the trained model together.

joblib.dump(
    best_pipeline,
    "titanic_pipeline.pkl"
)

print("\nPipeline saved successfully!")


# --------------------------------------------------
# 18. LOAD THE SAVED PIPELINE
# --------------------------------------------------

loaded_pipeline = joblib.load(
    "titanic_pipeline.pkl"
)

print("\nSaved pipeline loaded successfully!")


# --------------------------------------------------
# 19. PREDICT A NEW PASSENGER
# --------------------------------------------------

# Create one new passenger's raw data.
# Use the same input column names as the training data.

new_passenger = pd.DataFrame({
    "pclass": [2],
    "sex": ["male"],
    "age": [31],
    "sibsp": [0],
    "parch": [0],
    "fare": [10.50],
    "embarked": ["S"]
})

# No manual imputation, encoding, or scaling needed.
# The saved pipeline handles everything.

prediction = loaded_pipeline.predict(new_passenger)

print("\nNew Passenger Prediction:")

if prediction[0] == 1:
    print("The model predicts that the passenger survived.")
else:
    print("The model predicts that the passenger did not survive.")


# --------------------------------------------------
# END OF DAY 29
# --------------------------------------------------

# What you practiced:
# 1. Loading a dataset
# 2. Train-test splitting
# 3. SimpleImputer
# 4. OneHotEncoder
# 5. StandardScaler
# 6. ColumnTransformer
# 7. Pipeline
# 8. Cross-validation
# 9. GridSearchCV
# 10. Saving and loading a complete pipeline
# 11. Predicting new data

#Ek important concept yaad rakhna: ColumnTransformer alag-alag columns ko alag tareeqe se process karta hai, jabke Pipeline multiple steps ko sequence mein connect karta hai. Dono ko combine karna real-world ML projects mein bohat useful hai.
