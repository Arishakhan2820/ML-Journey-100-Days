# Day 27 – One-Hot Encoding | Handling Categorical Data

## 1. What Is One-Hot Encoding?

One-Hot Encoding is a technique used to convert **nominal categorical data into numerical data**.

Many machine learning algorithms work with numerical values, so we convert categories into numbers.

Example:

| Color |
|---|
| Yellow |
| Blue |
| Red |

Color is nominal data because Yellow, Blue, and Red have no natural order.

We should not assign:
- Yellow = 1
- Blue = 2
- Red = 3

This may make a model think that Red is greater than Blue. There is no such relationship.

Instead, we use One-Hot Encoding.

## 2. How Does One-Hot Encoding Work?

Create one separate column for every category.

| Color | Color_Yellow | Color_Blue | Color_Red |
|---|---:|---:|---:|
| Yellow | 1 | 0 | 0 |
| Blue | 0 | 1 | 0 |
| Red | 0 | 0 | 1 |
| Yellow | 1 | 0 | 0 |

- 1 means the category is present.
- 0 means the category is not present.

Each category gets its own column.

## 3. What Is the Dummy Variable Trap?

Suppose a column has three categories:

- Yellow
- Blue
- Red

One-Hot Encoding creates three columns.

However, in some linear models, these columns can create a problem called **multicollinearity**.

Multicollinearity means that input columns have a mathematical relationship with each other.

For example:

`Color_Yellow + Color_Blue + Color_Red = 1`

If two columns are zero, we can identify the third category automatically.

To avoid this problem, we can remove one dummy column.

| Color | Color_Blue | Color_Red |
|---|---:|---:|
| Yellow | 0 | 0 |
| Blue | 1 | 0 |
| Red | 0 | 1 |

Now:
- 0, 0 = Yellow
- 1, 0 = Blue
- 0, 1 = Red

For a column with `n` categories, we keep `n - 1` columns when using this approach.

**Important:** Dropping one category is commonly useful for linear and logistic regression. It is not necessary for every machine learning algorithm.

## 4. Dummy Variable Trap in Python

Using Pandas:

```python
import pandas as pd

df = pd.DataFrame({
    "Color": ["Yellow", "Blue", "Red", "Yellow"]
})

encoded = pd.get_dummies(
    df,
    columns=["Color"],
    drop_first=True,
    dtype=int
)

print(encoded)
```

`drop_first=True` removes the first dummy column.

## 5. One-Hot Encoding Using Scikit-learn

Scikit-learn provides `OneHotEncoder`.

```python
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(
    drop="first",
    sparse_output=False,
    handle_unknown="ignore"
)
```

Important parameters:

- `drop="first"` removes the first category's dummy column.
- `sparse_output=False` returns a normal dense array.
- `handle_unknown="ignore"` handles categories that were not seen during fitting.

## 6. What Is High Cardinality?

High cardinality means a categorical column contains many different categories.

Example: A car dataset may contain 32 different car brands.

If we apply One-Hot Encoding to all brands, we may create 32 new columns.

This increases the number of features, also called **dimensionality**.

More columns can increase memory usage and processing time.

## 7. Handling High Cardinality Using Most Frequent Categories

One solution is:

1. Count how often each category appears.
2. Keep the most frequent categories.
3. Replace less frequent categories with one common category, such as `"Uncommon"`.
4. Apply One-Hot Encoding.

Example:

| Brand | Count |
|---|---:|
| Toyota | 100 |
| Honda | 80 |
| Suzuki | 60 |
| Jaguar | 5 |
| Volvo | 3 |

If we choose a minimum frequency of 10:

- Toyota stays Toyota.
- Honda stays Honda.
- Suzuki stays Suzuki.
- Jaguar becomes Uncommon.
- Volvo becomes Uncommon.

This reduces the number of categories.

The frequency threshold depends on the dataset and problem.

## 8. Important: Avoid Data Leakage

In a real machine learning project:

1. Split the data into training and testing sets.
2. Fit the encoder using training data only.
3. Transform both training and testing data using that fitted encoder.

Do not fit the encoder on the complete dataset before splitting.

This helps prevent information from the test data leaking into training.

## 9. Quick Revision

| Concept | Meaning |
|---|---|
| One-Hot Encoding | Converts categories into separate binary columns |
| Nominal Data | Categories without a natural order |
| Dummy Variables | Binary columns created by One-Hot Encoding |
| Dummy Variable Trap | Multicollinearity caused by dependent dummy columns |
| `drop_first=True` | Removes the first dummy column in Pandas |
| `drop="first"` | Removes the first category in Scikit-learn |
| High Cardinality | A column with many unique categories |
| Uncommon | A group for less frequent categories |

## 10. Practice

1. What is the difference between ordinal and nominal data?
2. Why should we not assign simple numbers to colors?
3. What does One-Hot Encoding do?
4. What is the Dummy Variable Trap?
5. Why can high cardinality be a problem?
6. How can we group rare categories?
7. Why should we fit an encoder on training data only?

**Official Documentation:**
- Pandas: https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html
- Scikit-learn: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
