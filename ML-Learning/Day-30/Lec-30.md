# Day 30 – Function Transformer in Machine Learning

## 1. What Is Mathematical Transformation?

Mathematical transformation means applying a mathematical formula to our data to change its values.

For example, we can apply:

- Log transformation
- Reciprocal transformation
- Square transformation
- Square root transformation

We use these transformations to change the shape of our data.

## 2. Why Do We Transform Data?

Sometimes our numerical data is not normally distributed.

A transformation can make the distribution look more normal.

This may help some machine learning algorithms perform better.

For example:

- Linear Regression
- Logistic Regression

These algorithms can be affected by the distribution of data.

But algorithms like Decision Trees and Random Forests usually do not require normally distributed features.

**Important:** Making data normally distributed does not always improve a model. We should test the results.

## 3. What Is a Normal Distribution?

A normal distribution is a bell-shaped distribution.

Its values are mostly around the center.

<text>For example, imagine students' heights. Many students may have an average height, while fewer students are extremely short or extremely tall.</text>

Not every dataset follows a normal distribution.

Some data can be:

- Right-skewed
- Left-skewed
- Almost normally distributed

## 4. How Can We Check Normal Distribution?

We can use different methods.

### Method 1: Distribution Plot

A distribution plot shows how the values are spread.

It helps us understand the shape of our data.

### Method 2: Skewness

Skewness tells us whether the data is leaning to one side.

- Skewness near 0: approximately symmetric.
- Positive skewness: data has a longer right tail.
- Negative skewness: data has a longer left tail.

### Method 3: Q-Q Plot

Q-Q means Quantile-Quantile.

A Q-Q plot compares our data with a theoretical normal distribution.

How to read it:

- Points close to the straight line: data is closer to normal.
- Points far from the line: data is less normal.
- Curved points: the distribution may be skewed.
- Strong differences at the ends: the tails may be different.

A Q-Q plot is useful, but it does not prove that data is perfectly normal.

## 5. What Is FunctionTransformer?

Scikit-learn provides a class called `FunctionTransformer`.

It allows us to apply a mathematical function to our data.

We can use it for:

- Log transformation
- Reciprocal transformation
- Square transformation
- Square root transformation
- Our own custom functions

Import it like this:

```python
from sklearn.preprocessing import FunctionTransformer
```

## 6. Log Transformation

Log transformation applies a logarithm to each value.

Example:

```python
import numpy as np

np.log1p([0, 1, 10, 100])
```

`np.log1p(x)` calculates:

\[
\log(1+x)
\]

Why use it?

It reduces the effect of very large values.

It is especially useful for right-skewed data.

For example, imagine ticket prices:

- Some passengers paid very little.
- Some passengers paid very high prices.

The high values can make the distribution strongly right-skewed.

Log transformation can reduce this skewness.

**Important points:**

- Normal logarithm requires positive values.
- `np.log1p()` can also handle zero.
- `np.log1p()` cannot handle values smaller than -1.
- Log transformation does not guarantee a normal distribution.

## 7. Reciprocal Transformation

Reciprocal transformation means dividing 1 by each value.

Formula:

\[
f(x)=\frac{1}{x}
\]

Example:

```python
import numpy as np

data = np.array([1, 2, 4, 5])

result = 1 / data

print(result)
```

It changes large values into small values and small positive values into large values.

**Important:** A pure reciprocal transformation cannot handle zero.

If your data contains zero, you need a carefully chosen alternative, such as:

```python
1 / (x + 1)
```

This is a shifted reciprocal transformation, not the pure reciprocal formula.

## 8. Square Transformation

Square transformation multiplies a value by itself.

Formula:

\[
f(x)=x^2
\]

Example:

```python
import numpy as np

data = np.array([1, 2, 3, 4])

result = np.square(data)

print(result)
```

It makes larger absolute values grow faster.

It can sometimes help with left-skewed data.

However, it can also increase the effect of large values.

## 9. Square Root Transformation

Square root transformation calculates the square root of each value.

Formula:

\[
f(x)=\sqrt{x}
\]

Example:

```python
import numpy as np

data = np.array([1, 4, 9, 16])

result = np.sqrt(data)

print(result)
```

It reduces the difference between large and small non-negative values.

It can sometimes help with right-skewed data.

**Important:** Square root transformation requires non-negative values.

## 10. Which Transformation Should We Use?

| Data shape | Transformation to try |
|---|---|
| Right-skewed | Log |
| Right-skewed | Square root |
| Left-skewed | Square |
| Different situations | Reciprocal |

These are starting points, not fixed rules.

Always check the distribution and compare model performance.

## 11. Titanic Dataset Example

In the video, the Titanic dataset is used.

The example focuses on:

- `age`
- `fare`
- `survived`

Here:

- `age` and `fare` are input features.
- `survived` is the target column.

The `fare` column is right-skewed because some passengers paid much higher ticket prices.

The `age` column may already be closer to a normal distribution.

So, applying the same transformation to both columns may not be a good idea.

## 12. Applying FunctionTransformer

Example of log transformation:

```python
from sklearn.preprocessing import FunctionTransformer
import numpy as np

transformer = FunctionTransformer(np.log1p)

transformed_data = transformer.fit_transform(data)
```

We can also use other functions:

```python
# Square
FunctionTransformer(np.square)

# Square root
FunctionTransformer(np.sqrt)

# Reciprocal with a shift
FunctionTransformer(lambda x: 1 / (x + 1))
```

## 13. Why Transform Only the Required Column?

Imagine we have two columns:

- Age
- Fare

If only Fare is strongly right-skewed, we can transform Fare and leave Age unchanged.

This avoids applying unnecessary transformations to every column.

Scikit-learn's `ColumnTransformer` can help us apply different transformations to different columns.

## 14. Important Machine Learning Practice

Always split your data into training and testing sets before learning preprocessing parameters.

A Pipeline helps us apply the same preprocessing to training data and new data.

For reliable model comparison, use cross-validation.

Also remember:

- Transformation may improve accuracy.
- Transformation may reduce accuracy.
- Some algorithms are less sensitive to feature distribution.
- Choose the transformation based on results, not assumptions.

## 15. Quick Revision

- Mathematical transformation changes data using a formula.
- FunctionTransformer applies a function to data.
- Log transformation reduces the effect of large positive values.
- Reciprocal changes values using 1 divided by x.
- Square transformation calculates x².
- Square root transformation calculates √x.
- Q-Q plots help us check how close data is to a normal distribution.
- Right-skewed data is a common reason to try log transformation.
- Do not transform every column without checking it.
- Always compare model performance before and after transformation.

## Practice

1. What is FunctionTransformer?
2. Why do we use log transformation?
3. What is the difference between square and square root transformation?
4. Why can reciprocal transformation fail when data contains zero?
5. What does a Q-Q plot show?
6. Why should we not transform every column automatically?
7. Does a transformation always improve model accuracy?

**Goal:** Understand how mathematical transformations change numerical data and how to apply them using Scikit-learn.
