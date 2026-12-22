# Day 26 – Encoding Categorical Data
## Ordinal Encoding and Label Encoding

## 1. What is Categorical Data?

A dataset usually contains two main types of data:

1. Numerical Data
2. Categorical Data

**Numerical Data:** Data represented by numbers.

Examples:
- Age
- Height
- Salary
- Marks

**Categorical Data:** Data represented by names, labels, or groups.

Examples:
- Gender
- Nationality
- Education
- Product type
- City

Machine Learning algorithms often need numerical input. Therefore, we convert categorical values into numbers.

This process is called **Categorical Data Encoding**.

## 2. Types of Categorical Data

There are two main types:

### A. Nominal Data

Nominal data contains categories that do not have any specific order.

Examples:

- Pakistan, India, China
- Male, Female
- Red, Blue, Green
- Computer Science, Software Engineering

There is no category that is greater or smaller than another.

For example, Pakistan is not greater than India.

**Important:** One-Hot Encoding is commonly used for nominal input features.

### B. Ordinal Data

Ordinal data contains categories that have a meaningful order or ranking.

Examples:

**Education:**

1. High School
2. Undergraduate
3. Postgraduate

**Customer Reviews:**

1. Poor
2. Average
3. Good

Here, the categories have an order.

**Important:** Ordinal Encoding is used when categories have a meaningful order.

## 3. Why Do We Need Encoding?

Machine Learning algorithms often work with numerical values.

For example, a dataset may contain:

| Education |
|---|
| High School |
| Undergraduate |
| Postgraduate |

We can convert these categories into numbers:

| Education | Encoded Value |
|---|---:|
| High School | 0 |
| Undergraduate | 1 |
| Postgraduate | 2 |

Now the categorical column has numerical values.

This process is called encoding.

## 4. Ordinal Encoding

Ordinal Encoding converts ordered categories into numerical values.

We must tell the encoder the correct order of the categories.

### Example

Suppose we have a customer review column:

| Review |
|---|
| Poor |
| Average |
| Good |

We want this order:

- Poor = 0
- Average = 1
- Good = 2

Python:

```python
from sklearn.preprocessing import OrdinalEncoder

encoder = OrdinalEncoder(
    categories=[["Poor", "Average", "Good"]]
)

df["Review"] = encoder.fit_transform(
    df[["Review"]]
)
```

### Education Example

Suppose the education column contains:

- School
- Undergraduate
- Postgraduate

We can define this order:

```python
categories = [
    ["School", "Undergraduate", "Postgraduate"]
]
```

Then:

```python
encoder = OrdinalEncoder(categories=categories)

df["Education"] = encoder.fit_transform(
    df[["Education"]]
)
```

The encoder gives:

| Education | Encoded Value |
|---|---:|
| School | 0 |
| Undergraduate | 1 |
| Postgraduate | 2 |

### Important Points

- Ordinal Encoding is useful for ordered categories.
- We define the category order ourselves.
- The encoder follows the order we provide.
- If we do not define the order, the encoder may use its default ordering, which may not match the real meaning of the data.

## 5. Label Encoding

Label Encoding converts category labels into numerical values.

In Scikit-learn, `LabelEncoder` is mainly designed for the **target column (y)** in classification problems.

Examples of target values:

- Yes / No
- Spam / Not Spam
- Pass / Fail
- Cat / Dog

### Example

Suppose we have a target column called Purchased:

| Purchased |
|---|
| Yes |
| No |
| Yes |
| No |

Python:

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

df["Purchased"] = encoder.fit_transform(
    df["Purchased"]
)
```

The encoder converts the labels into numbers, for example:

| Purchased | Encoded Value |
|---|---:|
| No | 0 |
| Yes | 1 |

The exact mapping is determined by the encoder's class ordering.

### Why is it Called Label Encoding?

Because it converts class labels into numerical labels.

For example:

- No becomes 0.
- Yes becomes 1.

The numbers represent different classes. They do not mean that Yes is mathematically greater than No.

## 6. Difference Between Ordinal Encoding and Label Encoding

| Ordinal Encoding | Label Encoding |
|---|---|
| Used for ordered input categories | Mainly used for target labels |
| We define the category order | Encoder assigns class numbers |
| Example: Poor, Average, Good | Example: Yes, No |
| Preserves meaningful category order | Converts class names into numbers |

### Remember This Rule

- Ordered input feature → OrdinalEncoder
- Nominal input feature → OneHotEncoder (commonly)
- Classification target labels → LabelEncoder

Do not use `LabelEncoder` as a general replacement for encoding input columns.

## 7. Understanding X and y

In Machine Learning:

**X = Input Features**

These are the columns used to make predictions.

Examples:
- Age
- Gender
- Education
- Review

**y = Target Column**

This is the column we want to predict.

Example:
- Purchased

Suppose we want to predict whether a customer will purchase a product.

Then:

```python
X = df[["Age", "Education", "Review"]]

y = df["Purchased"]
```

Here:
- X contains the input information.
- y contains the answer we want the model to predict.

## 8. Train-Test Split Before Encoding

Before learning an encoding transformation, split the dataset into training and testing parts.

Why?

We want to avoid data leakage.

The encoder should learn from training data and then transform both training and testing data.

Example:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

Then:

```python
encoder.fit(X_train[["Education"]])

X_train["Education"] = encoder.transform(
    X_train[["Education"]]
)

X_test["Education"] = encoder.transform(
    X_test[["Education"]]
)
```

For a real project, use a Scikit-learn Pipeline or ColumnTransformer to apply transformations safely and consistently.

## 9. Complete Example from the Lesson

Imagine a customer dataset containing:

| Age | Gender | Review | Education | Purchased |
|---:|---|---|---|---|
| 25 | Male | Good | Undergraduate | Yes |
| 30 | Female | Average | Postgraduate | No |
| 22 | Male | Poor | School | No |

We can identify the columns:

| Column | Data Type | Encoding |
|---|---|---|
| Age | Numerical | No encoding needed |
| Gender | Nominal | One-Hot Encoding |
| Review | Ordinal | Ordinal Encoding |
| Education | Ordinal | Ordinal Encoding |
| Purchased | Target | Label Encoding |

The next lesson can cover One-Hot Encoding for nominal input columns.

## 10. Important Points to Remember

1. Categorical data contains labels or categories.
2. Nominal data has no meaningful order.
3. Ordinal data has a meaningful order.
4. Encoding converts categories into numerical values.
5. OrdinalEncoder is used for ordered input categories.
6. LabelEncoder is mainly used for target labels.
7. One-Hot Encoding is commonly used for nominal input features.
8. X represents input features.
9. y represents the target.
10. Split training and testing data before fitting encoders.
11. Never assume that category numbers automatically represent a meaningful ranking.

## 11. Practice Tasks

1. Create a dataset containing Gender, Education, Review and Purchased.
2. Identify nominal and ordinal columns.
3. Apply OrdinalEncoder to Education.
4. Apply OrdinalEncoder to Review.
5. Apply LabelEncoder to Purchased.
6. Print the original and encoded datasets.
7. Check the encoder's class mapping.
8. Try One-Hot Encoding on Gender.

## 12. Useful Documentation

- OrdinalEncoder: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html
- LabelEncoder: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.LabelEncoder.html
- OneHotEncoder: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
- Train Test Split: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html

**Final Reminder:** Always understand the type of categorical data before choosing an encoding technique.
