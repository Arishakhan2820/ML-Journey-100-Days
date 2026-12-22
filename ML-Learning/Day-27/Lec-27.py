# Day 27 – One-Hot Encoding
# Handling Categorical Data

# Install:
# pip install pandas scikit-learn

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# PART 1: Understanding One-Hot Encoding
# --------------------------------------------------

print("\nPART 1: Basic One-Hot Encoding")

df = pd.DataFrame({
    "Color": ["Yellow", "Blue", "Red", "Yellow", "Blue"]
})

print("\nOriginal Data:")
print(df)

# Convert categories into separate columns.
encoded_df = pd.get_dummies(
    df,
    columns=["Color"],
    dtype=int
)

print("\nOne-Hot Encoded Data:")
print(encoded_df)


# --------------------------------------------------
# PART 2: Understanding Dummy Variable Trap
# --------------------------------------------------

print("\nPART 2: Removing One Dummy Column")

# drop_first=True removes the first dummy column.
encoded_without_first = pd.get_dummies(
    df,
    columns=["Color"],
    drop_first=True,
    dtype=int
)

print("\nEncoded Data After Removing First Column:")
print(encoded_without_first)

# With two dummy columns:
# 0, 0 = the removed category
# 1, 0 = the first remaining category
# 0, 1 = the second remaining category


# --------------------------------------------------
# PART 3: Car Dataset
# --------------------------------------------------

print("\nPART 3: Car Dataset")

cars = pd.DataFrame({
    "Brand": [
        "Toyota", "Honda", "Suzuki", "Toyota", "Honda",
        "Toyota", "Suzuki", "Toyota", "Honda", "Toyota",
        "Suzuki", "Toyota", "Honda", "Suzuki", "Toyota",
        "Toyota", "Honda", "Suzuki", "Toyota", "Honda",
        "Toyota", "Suzuki", "Honda", "Toyota", "Suzuki",
        "Toyota", "Honda", "Suzuki", "Toyota", "Honda"
    ],

    "Kilometers": [
        30000, 40000, 50000, 25000, 60000,
        35000, 70000, 45000, 55000, 20000,
        65000, 38000, 48000, 75000, 28000,
        32000, 52000, 68000, 42000, 58000,
        22000, 72000, 62000, 36000, 80000,
        27000, 47000, 64000, 33000, 54000
    ],

    "Fuel": [
        "Petrol", "Diesel", "CNG", "Petrol", "Diesel",
        "CNG", "Petrol", "Diesel", "Petrol", "CNG",
        "Diesel", "Petrol", "CNG", "Diesel", "Petrol",
        "CNG", "Diesel", "Petrol", "CNG", "Diesel",
        "Petrol", "CNG", "Diesel", "Petrol", "CNG",
        "Diesel", "Petrol", "CNG", "Diesel", "Petrol"
    ],

    "Owner": [
        "First", "Second", "First", "Third", "First",
        "Second", "First", "First", "Third", "Second",
        "First", "First", "Second", "Third", "First",
        "Second", "First", "First", "Third", "Second",
        "First", "Third", "First", "Second", "First",
        "First", "Second", "Third", "First", "Second"
    ],

    "Selling_Price": [
        800000, 650000, 400000, 900000, 550000,
        350000, 300000, 750000, 500000, 850000,
        450000, 780000, 420000, 280000, 920000,
        370000, 530000, 320000, 700000, 480000,
        880000, 260000, 510000, 820000, 310000,
        950000, 460000, 290000, 770000, 490000
    ]
})

print("\nOriginal Car Dataset:")
print(cars.head())

print("\nBrand Counts:")
print(cars["Brand"].value_counts())

print("\nFuel Counts:")
print(cars["Fuel"].value_counts())

print("\nOwner Counts:")
print(cars["Owner"].value_counts())


# --------------------------------------------------
# PART 4: One-Hot Encoding Using Pandas
# --------------------------------------------------

print("\nPART 4: Pandas One-Hot Encoding")

pandas_encoded = pd.get_dummies(
    cars,
    columns=["Fuel", "Owner"],
    drop_first=True,
    dtype=int
)

print("\nPandas Encoded Dataset:")
print(pandas_encoded.head())

# We did not encode Brand here.
# We will handle it separately because it has
# many possible categories in real car datasets.


# --------------------------------------------------
# PART 5: One-Hot Encoding Using Scikit-learn
# --------------------------------------------------

print("\nPART 5: Scikit-learn OneHotEncoder")

# Separate input features and target.
X = cars[["Brand", "Kilometers", "Fuel", "Owner"]]
y = cars["Selling_Price"]

# Split before fitting the encoder.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Select categorical columns.
categorical_columns = ["Fuel", "Owner"]

# Create encoder.
encoder = OneHotEncoder(
    drop="first",
    sparse_output=False,
    handle_unknown="ignore"
)

# Fit using training data only.
X_train_encoded = encoder.fit_transform(
    X_train[categorical_columns]
)

# Transform test data using the same encoder.
X_test_encoded = encoder.transform(
    X_test[categorical_columns]
)

print("\nTraining Encoded Data:")
print(X_train_encoded)

print("\nTesting Encoded Data:")
print(X_test_encoded)

print("\nNew Column Names:")
print(encoder.get_feature_names_out(categorical_columns))


# --------------------------------------------------
# PART 6: Handling High Cardinality
# --------------------------------------------------

print("\nPART 6: Grouping Rare Categories")

# Example dataset with many brand categories.
brand_data = pd.Series([
    "Toyota", "Toyota", "Toyota", "Toyota", "Toyota",
    "Honda", "Honda", "Honda", "Honda",
    "Suzuki", "Suzuki", "Suzuki",
    "BMW", "BMW",
    "Jaguar",
    "Volvo",
    "Datsun"
])

print("\nOriginal Brand Counts:")
print(brand_data.value_counts())

# Keep categories that appear at least 3 times.
minimum_frequency = 3

# Find frequent categories.
frequent_brands = brand_data.value_counts()

frequent_brands = frequent_brands[
    frequent_brands >= minimum_frequency
].index

# Replace less frequent categories with Uncommon.
brand_grouped = brand_data.where(
    brand_data.isin(frequent_brands),
    "Uncommon"
)

print("\nBrands After Grouping:")
print(brand_grouped.value_counts())

# Now apply One-Hot Encoding.
brand_encoded = pd.get_dummies(
    brand_grouped,
    prefix="Brand",
    dtype=int
)

print("\nEncoded Brand Data:")
print(brand_encoded)


# --------------------------------------------------
# FINAL REVISION
# --------------------------------------------------

print("\nDay 27 Practice Completed!")

print("""
Today we learned:

1. One-Hot Encoding
2. Dummy Variables
3. Dummy Variable Trap
4. drop_first=True
5. Scikit-learn OneHotEncoder
6. High Cardinality
7. Grouping Rare Categories
8. Avoiding Data Leakage
""")
# Important: Is code mein car dataset practice ke liye khud banaya gaya hai, isliye kisi external CSV ki zaroorat nahi. OneHotEncoder ka sparse_output=False recent Scikit-learn versions ke liye hai.
