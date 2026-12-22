# Day 30 – Function Transformer in Machine Learning
# Python Practice Code

# Install the required libraries:
# pip install numpy pandas matplotlib seaborn scikit-learn scipy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# --------------------------------------------------
# 1. Load Titanic Dataset
# --------------------------------------------------

df = sns.load_dataset("titanic")

# Select only the columns we need.
df = df[["age", "fare", "survived"]]

# Remove rows where the target is missing.
df = df.dropna(subset=["survived"])

print("First five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())


# --------------------------------------------------
# 2. Understand the Data Distribution
# --------------------------------------------------

# Plot Age and Fare distributions.

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
sns.histplot(df["age"].dropna(), kde=True)
plt.title("Age Distribution")

plt.subplot(1, 2, 2)
sns.histplot(df["fare"].dropna(), kde=True)
plt.title("Fare Distribution")

plt.tight_layout()
plt.show()


# --------------------------------------------------
# 3. Check Skewness
# --------------------------------------------------

print("Age skewness:", df["age"].skew())
print("Fare skewness:", df["fare"].skew())

# A positive value means right skew.
# A negative value means left skew.
# A value near zero means approximately symmetric.


# --------------------------------------------------
# 4. Check Distribution Using Q-Q Plot
# --------------------------------------------------

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
stats.probplot(df["age"].dropna(), dist="norm", plot=plt)
plt.title("Age Q-Q Plot")

plt.subplot(1, 2, 2)
stats.probplot(df["fare"].dropna(), dist="norm", plot=plt)
plt.title("Fare Q-Q Plot")

plt.tight_layout()
plt.show()

# Points close to the straight line suggest
# that the data is closer to normal.


# --------------------------------------------------
# 5. Understand Different Transformations
# --------------------------------------------------

data = np.array([1, 2, 3, 4, 5])

# Log transformation
log_result = np.log1p(data)

# Reciprocal transformation
reciprocal_result = 1 / data

# Square transformation
square_result = np.square(data)

# Square root transformation
sqrt_result = np.sqrt(data)

print("\nOriginal data:")
print(data)

print("\nLog transformation:")
print(log_result)

print("\nReciprocal transformation:")
print(reciprocal_result)

print("\nSquare transformation:")
print(square_result)

print("\nSquare root transformation:")
print(sqrt_result)


# --------------------------------------------------
# 6. Create FunctionTransformer Objects
# --------------------------------------------------

log_transformer = FunctionTransformer(np.log1p)

reciprocal_transformer = FunctionTransformer(
    lambda x: 1 / (x + 1)
)

square_transformer = FunctionTransformer(np.square)

sqrt_transformer = FunctionTransformer(np.sqrt)

# Test the log transformer.
print("\nFunctionTransformer example:")
print(log_transformer.fit_transform(data.reshape(-1, 1)))


# --------------------------------------------------
# 7. Prepare Features and Target
# --------------------------------------------------

X = df[["age", "fare"]]
y = df["survived"]

# Split before fitting preprocessing.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 8. Create a Function to Build a Model
# --------------------------------------------------

def build_model(transform_fare=False):

    # Age preprocessing:
    # Fill missing values and scale the column.
    age_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Fare preprocessing:
    # Fill missing values first.
    fare_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    # Apply log transformation only when requested.
    if transform_fare:
        fare_steps.append(
            ("log", FunctionTransformer(np.log1p))
        )

    # Scale Fare.
    fare_steps.append(
        ("scaler", StandardScaler())
    )

    fare_pipeline = Pipeline(fare_steps)

    # Apply different preprocessing to different columns.
    preprocessor = ColumnTransformer([
        ("age", age_pipeline, ["age"]),
        ("fare", fare_pipeline, ["fare"])
    ])

    # Complete machine learning pipeline.
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    return model


# --------------------------------------------------
# 9. Train Model Without Transformation
# --------------------------------------------------

model_without_transform = build_model(
    transform_fare=False
)

model_without_transform.fit(X_train, y_train)

predictions_without = model_without_transform.predict(X_test)

accuracy_without = accuracy_score(
    y_test,
    predictions_without
)

print("\nAccuracy without transformation:")
print(accuracy_without)


# --------------------------------------------------
# 10. Train Model With Log Transformation
# --------------------------------------------------

model_with_transform = build_model(
    transform_fare=True
)

model_with_transform.fit(X_train, y_train)

predictions_with = model_with_transform.predict(X_test)

accuracy_with = accuracy_score(
    y_test,
    predictions_with
)

print("\nAccuracy with log transformation:")
print(accuracy_with)


# --------------------------------------------------
# 11. Compare Results
# --------------------------------------------------

print("\nModel Comparison")

print("Without transformation:", accuracy_without)

print("With log transformation:", accuracy_with)

# Remember:
# Transformation does not always improve accuracy.
# Your results may be different from the video.


# --------------------------------------------------
# 12. Classification Report
# --------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions_with
    )
)


# --------------------------------------------------
# 13. Cross-Validation
# --------------------------------------------------

# Cross-validation gives a more reliable performance estimate.
# The complete pipeline is fitted separately in each fold.

cv_scores = cross_val_score(
    model_with_transform,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nCross-validation scores:")
print(cv_scores)

print("\nAverage cross-validation accuracy:")
print(cv_scores.mean())


# --------------------------------------------------
# 14. Compare Fare Before and After Log Transformation
# --------------------------------------------------

fare_values = df["fare"].dropna().values

fare_log = np.log1p(fare_values)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
sns.histplot(fare_values, kde=True)
plt.title("Fare Before Log Transformation")

plt.subplot(1, 2, 2)
sns.histplot(fare_log, kde=True)
plt.title("Fare After Log Transformation")

plt.tight_layout()
plt.show()


# --------------------------------------------------
# 15. Compare Q-Q Plots
# --------------------------------------------------

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
stats.probplot(fare_values, dist="norm", plot=plt)
plt.title("Fare Before Transformation")

plt.subplot(1, 2, 2)
stats.probplot(fare_log, dist="norm", plot=plt)
plt.title("Fare After Log Transformation")

plt.tight_layout()
plt.show()


# --------------------------------------------------
# 16. Try Other Transformations
# --------------------------------------------------

# These examples are for experimentation.
# They are not guaranteed to improve model performance.

transformations = {
    "Log": np.log1p,
    "Reciprocal": lambda x: 1 / (x + 1),
    "Square": np.square,
    "Square Root": np.sqrt
}

for name, function in transformations.items():

    transformed_values = function(fare_values)

    print(f"\n{name} Transformation")
    print("Skewness:", pd.Series(transformed_values).skew())


# --------------------------------------------------
# END OF DAY 30
# --------------------------------------------------

# Practice:
# 1. Try log transformation on Fare.
# 2. Try square root transformation on Fare.
# 3. Compare their distributions.
# 4. Compare model accuracy.
# 5. Check whether transformation actually helped.

# Ek important baat: Code mein Fare par log transformation apply ki hai, Age par nahi, kyun ke har column ko transform karna zaroori nahi hota. Model ka result run karne par different aa sakta hai.
