# Day 26 – Encoding Categorical Data
# Ordinal Encoding and Label Encoding

# Install required libraries:
# pip install pandas scikit-learn


# --------------------------------------------------
# 1. IMPORT LIBRARIES
# --------------------------------------------------

import pandas as pd

from sklearn.preprocessing import (
    OrdinalEncoder,
    LabelEncoder,
    OneHotEncoder
)

from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 2. CREATE A SAMPLE CUSTOMER DATASET
# --------------------------------------------------

# This example is based on the customer dataset
# explained in the lesson.

data = {
    "Age": [
        25, 30, 22, 35, 28,
        40, 24, 32, 27, 45,
        21, 38, 29, 33, 26,
        31, 23, 42, 36, 20
    ],

    "Gender": [
        "Male", "Female", "Male", "Female", "Male",
        "Female", "Female", "Male", "Female", "Male",
        "Male", "Female", "Male", "Female", "Male",
        "Female", "Male", "Female", "Male", "Female"
    ],

    "Review": [
        "Good", "Average", "Poor", "Good", "Average",
        "Poor", "Good", "Average", "Good", "Poor",
        "Average", "Good", "Poor", "Average", "Good",
        "Poor", "Average", "Good", "Average", "Poor"
    ],

    "Education": [
        "Undergraduate", "Postgraduate", "School",
        "Postgraduate", "Undergraduate",
        "School", "Undergraduate", "Postgraduate",
        "School", "Undergraduate",
        "Postgraduate", "School", "Undergraduate",
        "Postgraduate", "School",
        "Undergraduate", "School", "Postgraduate",
        "Undergraduate", "School"
    ],

    "Purchased": [
        "Yes", "No", "No", "Yes", "Yes",
        "No", "Yes", "No", "No", "Yes",
        "No", "Yes", "Yes", "No", "No",
        "Yes", "No", "Yes", "No", "Yes"
    ]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

print("\nDataset Information:")
print(df.info())


# --------------------------------------------------
# 3. UNDERSTAND CATEGORICAL DATA
# --------------------------------------------------

print("\nUnique Values in Each Categorical Column:")

for column in ["Gender", "Review", "Education", "Purchased"]:
    print(column, ":", df[column].unique())


# --------------------------------------------------
# 4. ORDINAL ENCODING
# --------------------------------------------------

# Ordinal Encoding is used when categories
# have a meaningful order.

# Review order:
# Poor = 0
# Average = 1
# Good = 2

review_encoder = OrdinalEncoder(
    categories=[["Poor", "Average", "Good"]]
)

df["Review_Encoded"] = review_encoder.fit_transform(
    df[["Review"]]
).astype(int)

print("\nReview Encoding:")

print(
    df[["Review", "Review_Encoded"]].head(10)
)


# --------------------------------------------------
# 5. ORDINAL ENCODING FOR EDUCATION
# --------------------------------------------------

# Education order:
# School = 0
# Undergraduate = 1
# Postgraduate = 2

education_encoder = OrdinalEncoder(
    categories=[[
        "School",
        "Undergraduate",
        "Postgraduate"
    ]]
)

df["Education_Encoded"] = education_encoder.fit_transform(
    df[["Education"]]
).astype(int)

print("\nEducation Encoding:")

print(
    df[["Education", "Education_Encoded"]].head(10)
)


# --------------------------------------------------
# 6. LABEL ENCODING
# --------------------------------------------------

# Purchased is our target column.
# LabelEncoder is mainly used for target labels.

label_encoder = LabelEncoder()

df["Purchased_Encoded"] = label_encoder.fit_transform(
    df["Purchased"]
)

print("\nPurchased Label Encoding:")

print(
    df[["Purchased", "Purchased_Encoded"]]
)

print("\nLabel Mapping:")

for number, category in enumerate(label_encoder.classes_):
    print(category, "=", number)


# --------------------------------------------------
# 7. UNDERSTANDING X AND y
# --------------------------------------------------

# X = Input features
# y = Target column

X = df[
    ["Age", "Gender", "Review", "Education"]
]

y = df["Purchased"]

print("\nInput Features (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())


# --------------------------------------------------
# 8. TRAIN-TEST SPLIT
# --------------------------------------------------

# Split the original data before fitting encoders.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)


# --------------------------------------------------
# 9. FIT ORDINAL ENCODERS ON TRAINING DATA
# --------------------------------------------------

# Define the correct order of categories.

review_encoder = OrdinalEncoder(
    categories=[["Poor", "Average", "Good"]]
)

education_encoder = OrdinalEncoder(
    categories=[[
        "School",
        "Undergraduate",
        "Postgraduate"
    ]]
)

# Learn from training data only.

X_train[["Review"]] = review_encoder.fit_transform(
    X_train[["Review"]]
)

X_test[["Review"]] = review_encoder.transform(
    X_test[["Review"]]
)

X_train[["Education"]] = education_encoder.fit_transform(
    X_train[["Education"]]
)

X_test[["Education"]] = education_encoder.transform(
    X_test[["Education"]]
)

print("\nEncoded Training Input:")
print(X_train.head())

print("\nEncoded Testing Input:")
print(X_test.head())


# --------------------------------------------------
# 10. LABEL ENCODE THE TARGET
# --------------------------------------------------

# Fit the label encoder using training target labels.

target_encoder = LabelEncoder()

y_train_encoded = target_encoder.fit_transform(y_train)

y_test_encoded = target_encoder.transform(y_test)

print("\nEncoded Training Target:")
print(y_train_encoded)

print("\nEncoded Testing Target:")
print(y_test_encoded)

print("\nTarget Class Mapping:")

for number, category in enumerate(target_encoder.classes_):
    print(category, "=", number)


# --------------------------------------------------
# 11. ONE-HOT ENCODING (EXTRA PRACTICE)
# --------------------------------------------------

# Gender is nominal data.
# Male and Female have no meaningful order.
# One-Hot Encoding is suitable for this column.

one_hot_encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

gender_encoded = one_hot_encoder.fit_transform(
    df[["Gender"]]
)

gender_columns = one_hot_encoder.get_feature_names_out(
    ["Gender"]
)

gender_df = pd.DataFrame(
    gender_encoded,
    columns=gender_columns
)

print("\nOne-Hot Encoded Gender:")
print(gender_df.head(10))


# --------------------------------------------------
# 12. FINAL COMPARISON
# --------------------------------------------------

print("\nOriginal and Encoded Data:")

print(
    df[
        [
            "Review",
            "Review_Encoded",
            "Education",
            "Education_Encoded",
            "Purchased",
            "Purchased_Encoded"
        ]
    ].head(10)
)


# --------------------------------------------------
# 13. FINAL SUMMARY
# --------------------------------------------------

print("\nDay 26 Practice Completed!")

print("1. Identified categorical data.")
print("2. Understood nominal and ordinal data.")
print("3. Applied Ordinal Encoding.")
print("4. Applied Label Encoding.")
print("5. Understood X and y.")
print("6. Performed Train-Test Split.")
print("7. Applied One-Hot Encoding.")

# IMPORTANT:
# OrdinalEncoder is used for ordered input categories.
# LabelEncoder is mainly used for target labels.
# OneHotEncoder is commonly used for nominal input features.
# Always fit encoders on training data and transform test data
# using the same fitted encoder.

# Bas itna yaad rakhna: Review aur Education ordered categories hain, isliye Ordinal Encoding. Purchased target hai, isliye Label Encoding. Gender unordered category hai, isliye One-Hot Encoding.
