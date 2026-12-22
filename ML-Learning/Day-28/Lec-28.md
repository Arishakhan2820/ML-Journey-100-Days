# Day 28 – Column Transformer in Machine Learning

## 1. What Is ColumnTransformer?

In a machine learning dataset, different columns may need different preprocessing techniques.

For example:

| Column | Data Type | Preprocessing |
|---|---|---|
| Age | Numerical | No transformation |
| Gender | Nominal | One-Hot Encoding |
| Fever | Numerical | Missing Value Imputation |
| Cough | Ordinal | Ordinal Encoding |
| City | Nominal | One-Hot Encoding |

If we process every column separately, the code becomes long and difficult to manage.

Scikit-learn provides a class called **ColumnTransformer** to solve this problem.

It allows us to apply different transformations to different columns in one place.

## 2. Why Do We Need ColumnTransformer?

Imagine we have a patient dataset.

We need to:
- Fill missing values in the Fever column.
- Apply Ordinal Encoding to the Cough column.
- Apply One-Hot Encoding to Gender.
- Apply One-Hot Encoding to City.
- Keep Age unchanged.

Without ColumnTransformer, we need to process each column separately and combine the results manually.

With ColumnTransformer, we can define all these transformations together.

## 3. Import Required Libraries

```python
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
```

## 4. Understanding ColumnTransformer Syntax

```python
transformer = ColumnTransformer(
    transformers=[
        ("name1", transformer1, columns1),
        ("name2", transformer2, columns2),
        ("name3", transformer3, columns3)
    ],
    remainder="passthrough"
)
```

Every transformation is defined using a tuple containing three things:

1. **Name:** A name for the transformation.
2. **Transformer:** The preprocessing object.
3. **Columns:** The columns where the transformation should be applied.

Example:

```python
("imputer", SimpleImputer(strategy="median"), ["Fever"])
```

This means:
- Name: imputer
- Transformer: SimpleImputer
- Column: Fever

## 5. What Is remainder?

The `remainder` parameter tells ColumnTransformer what to do with columns that are not included in the transformations.

There are two important options:

| Option | Meaning |
|---|---|
| `remainder="drop"` | Remove unused columns |
| `remainder="passthrough"` | Keep unused columns unchanged |

Example:

```python
remainder="passthrough"
```

This keeps the Age column unchanged if we do not include it in another transformation.

## 6. Example: Patient Dataset

Suppose our dataset contains:

- Age
- Gender
- Fever
- Cough
- City

We want to apply different transformations:

**Fever:**
- It contains missing values.
- Use SimpleImputer to fill them.

**Cough:**
- It contains Mild and Strong.
- Use OrdinalEncoder because these categories have an order.

**Gender and City:**
- They are nominal categorical columns.
- Use OneHotEncoder.

**Age:**
- Keep it unchanged using passthrough.

## 7. Creating ColumnTransformer

```python
transformer = ColumnTransformer(
    transformers=[
        ("imputer", SimpleImputer(strategy="median"), ["Fever"]),

        ("ordinal", OrdinalEncoder(
            categories=[["Mild", "Strong"]]
        ), ["Cough"]),

        ("onehot", OneHotEncoder(
            drop="first",
            sparse_output=False,
            handle_unknown="ignore"
        ), ["Gender", "City"])
    ],
    remainder="passthrough"
)
```

## 8. Fit and Transform

First, split the data into training and testing sets.

```python
X_train, X_test = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)
```

Then fit the transformer on training data:

```python
X_train_transformed = transformer.fit_transform(X_train)
```

Transform the test data using the same fitted transformer:

```python
X_test_transformed = transformer.transform(X_test)
```

Important:

- `fit_transform()` learns preprocessing information and transforms training data.
- `transform()` applies the learned transformations to new data.

This helps prevent data leakage.

## 9. Important Methods

| Method | Purpose |
|---|---|
| `fit()` | Learns transformation information |
| `transform()` | Applies transformations |
| `fit_transform()` | Learns and transforms together |
| `get_feature_names_out()` | Shows the output column names |

## 10. Important Points to Remember

1. ColumnTransformer is part of Scikit-learn.
2. It applies different transformations to different columns.
3. Each transformation is defined using a tuple.
4. `remainder="passthrough"` keeps unused columns.
5. `remainder="drop"` removes unused columns.
6. Always fit preprocessing transformations on training data only.
7. ColumnTransformer makes preprocessing code shorter and easier to manage.

## 11. Quick Practice Questions

1. What is ColumnTransformer?
2. Why do we need it?
3. What are the three parts of a transformation tuple?
4. What is the difference between `drop` and `passthrough`?
5. Why do we use SimpleImputer?
6. Why do we use OrdinalEncoder for Cough?
7. Why do we use OneHotEncoder for Gender and City?
8. What is the difference between `fit_transform()` and `transform()`?

**Official Documentation:**

https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html
