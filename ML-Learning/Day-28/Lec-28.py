# Day 28 – Column Transformer
# Machine Learning Practice

# Install:
# pip install pandas scikit-learn

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# PART 1: Create a Patient Dataset
# --------------------------------------------------

data = {
    "Age": [
        25, 30, 45, 35, 50,
        28, 40, 32, 55, 42,
        26, 38, 48, 33, 60,
        29, 44, 36, 52, 31
    ],

    "Gender": [
        "Male", "Female", "Male", "Female", "Male",
        "Female", "Male", "Female", "Male", "Female",
        "Male", "Female", "Male", "Female", "Male",
        "Female", "Male", "Female", "Male", "Female"
    ],

    "Fever": [
        98.5, 101.2, None, 99.1, 102.0,
        100.5, 98.8, None, 103.0, 99.5,
        101.0, 98.6, 102.5, None, 100.2,
        99.0, 101.5, 98.9, None, 100.8
    ],

    "Cough": [
        "Mild", "Strong", "Mild", "Strong", "Mild",
        "Mild", "Strong", "Mild", "Strong", "Mild",
        "Strong", "Mild", "Strong", "Mild", "Strong",
        "Mild", "Strong", "Mild", "Strong", "Mild"
    ],

    "City": [
        "Lahore", "Karachi", "Delhi", "Mumbai", "Lahore",
        "Delhi", "Karachi", "Mumbai", "Lahore", "Delhi",
        "Karachi", "Mumbai", "Delhi", "Lahore", "Karachi",
        "Mumbai", "Delhi", "Lahore", "Karachi", "Mumbai"
    ]
}

df = pd.DataFrame(data)

print("\nOriginal Dataset:")
print(df)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# --------------------------------------------------
# PART 2: Understand the Columns
# --------------------------------------------------

# Numerical column:
# Age

# Numerical column with missing values:
# Fever

# Ordinal categorical column:
# Cough (Mild < Strong)

# Nominal categorical columns:
# Gender and City


# --------------------------------------------------
# PART 3: Split the Dataset
# --------------------------------------------------

X = df

X_train, X_test = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:")
print(X_train)

print("\nTesting Data:")
print(X_test)


# --------------------------------------------------
# PART 4: Create Individual Transformers
# --------------------------------------------------

# 1. Fill missing Fever values using the median.
imputer = SimpleImputer(strategy="median")


# 2. Convert Cough categories into numbers.
ordinal_encoder = OrdinalEncoder(
    categories=[["Mild", "Strong"]]
)


# 3. Convert Gender and City into binary columns.
onehot_encoder = OneHotEncoder(
    drop="first",
    sparse_output=False,
    handle_unknown="ignore"
)


# --------------------------------------------------
# PART 5: Create ColumnTransformer
# --------------------------------------------------

transformer = ColumnTransformer(
    transformers=[

        # Apply SimpleImputer to Fever.
        ("imputer", imputer, ["Fever"]),

        # Apply OrdinalEncoder to Cough.
        ("ordinal", ordinal_encoder, ["Cough"]),

        # Apply OneHotEncoder to Gender and City.
        ("onehot", onehot_encoder, ["Gender", "City"])

    ],

    # Keep all other columns unchanged.
    remainder="passthrough"
)


# --------------------------------------------------
# PART 6: Fit and Transform Training Data
# --------------------------------------------------

X_train_transformed = transformer.fit_transform(X_train)

print("\nTransformed Training Data:")
print(X_train_transformed)

print("\nTraining Data Shape:")
print(X_train_transformed.shape)


# --------------------------------------------------
# PART 7: Transform Testing Data
# --------------------------------------------------

# Do not fit again on test data.
# Use the same fitted transformer.

X_test_transformed = transformer.transform(X_test)

print("\nTransformed Testing Data:")
print(X_test_transformed)

print("\nTesting Data Shape:")
print(X_test_transformed.shape)


# --------------------------------------------------
# PART 8: Get New Column Names
# --------------------------------------------------

feature_names = transformer.get_feature_names_out()

print("\nNew Feature Names:")
print(feature_names)


# --------------------------------------------------
# PART 9: Convert Output into DataFrames
# --------------------------------------------------

train_df = pd.DataFrame(
    X_train_transformed,
    columns=feature_names,
    index=X_train.index
)

test_df = pd.DataFrame(
    X_test_transformed,
    columns=feature_names,
    index=X_test.index
)

print("\nFinal Training DataFrame:")
print(train_df)

print("\nFinal Testing DataFrame:")
print(test_df)


# --------------------------------------------------
# FINAL REVISION
# --------------------------------------------------

print("\nColumnTransformer Practice Completed!")

print("""
Today we learned:

1. ColumnTransformer
2. SimpleImputer
3. OrdinalEncoder
4. OneHotEncoder
5. Remainder Passthrough
6. Fit and Transform
7. Feature Names
8. Handling Multiple Columns Together
""")

#Ek important baat: Is lesson mein humne ColumnTransformer seekha. Agla natural step Scikit-learn Pipeline hai, jisme preprocessing aur machine learning model ko ek complete workflow mein connect karna seekhoge.
