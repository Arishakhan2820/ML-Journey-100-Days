# Day 29 – Machine Learning Pipelines A–Z

## 1. What Is a Machine Learning Pipeline?

A **Pipeline** is a tool in Scikit-learn that connects multiple machine learning steps together.

Think of it like a factory:

1. Raw data enters.
2. Missing values are fixed.
3. Categorical data is encoded.
4. Numerical data is scaled.
5. A machine learning model makes predictions.

Each step gives its output to the next step automatically.

### Simple Example

Without a pipeline, we must write and manage every preprocessing step separately.

With a pipeline, we connect all steps once and let Scikit-learn handle them.

## 2. Why Do We Use Pipelines?

Pipelines are useful because they:

- Make code shorter and cleaner.
- Apply the same preprocessing to training and test data.
- Reduce mistakes.
- Help prevent data leakage when used correctly.
- Make model deployment easier.
- Work with cross-validation and hyperparameter tuning.

**Important:** The same preprocessing steps must be used when the model receives new data in production.

## 3. Example: Titanic Dataset

We will use the Titanic dataset to predict whether a passenger survived.

Our target column is:

- `survived = 0`: Passenger did not survive.
- `survived = 1`: Passenger survived.

Some useful input columns are:

- `pclass`: Passenger class.
- `sex`: Passenger gender.
- `age`: Passenger age.
- `sibsp`: Number of siblings or spouses.
- `parch`: Number of parents or children.
- `fare`: Ticket price.
- `embarked`: Boarding location.

We remove unnecessary columns such as passenger name and ticket ID for this example.

## 4. Train-Test Split

We divide our dataset into two parts:

- **Training data:** Used to teach the model.
- **Testing data:** Used to check how well the model performs on unseen data.

We split the data before fitting preprocessing steps.

This helps prevent **data leakage**.

## 5. What Is Data Leakage?

Data leakage happens when information from the test data accidentally influences model training.

For example:

If we calculate missing-value averages using the entire dataset before splitting, information from the test set can enter the training process.

A pipeline helps avoid this problem because preprocessing is fitted on training data during model training.

## 6. What Is SimpleImputer?

`SimpleImputer` fills missing values.

Two common strategies are:

- `mean`: Replaces missing numerical values with the average.
- `most_frequent`: Replaces missing values with the most common value.

Example:

If ages are:

`20, 25, 30, NaN, 35`

The mean strategy calculates the average using available values and fills the missing age.

## 7. What Is OneHotEncoder?

Machine learning models usually need numerical input.

`OneHotEncoder` converts categorical values into numerical columns.

Example:

Gender:

| Gender |
|---|
| Male |
| Female |

After one-hot encoding:

| Male | Female |
|---:|---:|
| 1 | 0 |
| 0 | 1 |

We can use:

`handle_unknown="ignore"`

This prevents errors when new categories appear in future data.

## 8. What Is StandardScaler?

`StandardScaler` changes numerical values to a similar scale.

It uses the mean and standard deviation of the training data.

This is useful for models such as Logistic Regression, which can be affected by features having very different scales.

## 9. What Is ColumnTransformer?

**ColumnTransformer** lets us apply different preprocessing steps to different columns.

For example:

| Columns | Transformation |
|---|---|
| Age, Fare | Fill missing values + scale |
| Sex, Embarked | Fill missing values + One-Hot Encoding |
| Other columns | Can be passed through or dropped |

Why do we need it?

Because numerical and categorical columns need different preprocessing.

ColumnTransformer combines their transformed outputs into one dataset.

### Basic Syntax

```python
from sklearn.compose import ColumnTransformer

transformer = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ],
    remainder="drop"
)
```

- `num`: Name of the numerical transformation.
- `cat`: Name of the categorical transformation.
- `numerical_pipeline`: Steps for numerical columns.
- `categorical_pipeline`: Steps for categorical columns.
- `remainder="drop"`: Removes columns that were not selected.

## 10. What Is a Pipeline Inside a ColumnTransformer?

We can create separate pipelines for numerical and categorical data.

**Numerical pipeline:**

1. Fill missing values.
2. Scale numerical values.

**Categorical pipeline:**

1. Fill missing values.
2. Apply One-Hot Encoding.

Then ColumnTransformer combines both pipelines.

## 11. Creating the Main Pipeline

After preprocessing, we add a machine learning model.

```python
from sklearn.pipeline import Pipeline

model_pipeline = Pipeline([
    ("preprocessing", transformer),
    ("model", LogisticRegression())
])
```

The pipeline automatically performs:

1. Preprocessing.
2. Model training.

We only need to call:

```python
model_pipeline.fit(X_train, y_train)
```

For predictions:

```python
predictions = model_pipeline.predict(X_test)
```

## 12. Pipeline vs make_pipeline

Scikit-learn provides two ways to create pipelines.

### Pipeline

We provide a name for every step.

```python
Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])
```

### make_pipeline

Scikit-learn automatically creates step names.

```python
make_pipeline(
    StandardScaler(),
    LogisticRegression()
)
```

Both create pipelines.

Use `Pipeline` when you want clear, custom step names. Use `make_pipeline` for simpler code.

## 13. fit(), transform() and fit_transform()

These methods are important.

- `fit()`: Learns information from the data.
- `transform()`: Applies an already learned transformation.
- `fit_transform()`: Learns and applies the transformation.

For a pipeline that includes a model:

```python
pipeline.fit(X_train, y_train)
```

For a preprocessing-only pipeline:

```python
pipeline.fit_transform(X_train)
```

When a pipeline contains a model, use `fit()` to train the complete pipeline.

## 14. Saving a Pipeline

We can save the complete trained pipeline using Joblib.

```python
import joblib

joblib.dump(model_pipeline, "titanic_pipeline.pkl")
```

Load it later:

```python
model = joblib.load("titanic_pipeline.pkl")
```

Now we can pass new raw passenger data directly to the saved pipeline.

We do not need to manually repeat imputation, scaling, or encoding.

**Important:** Save the complete pipeline, not only the model.

Only load trusted Joblib files because loading an untrusted pickle-based file can execute unsafe code.

## 15. Cross-Validation with a Pipeline

Cross-validation checks model performance using different training and validation splits.

For example, in 5-fold cross-validation:

1. Divide data into five parts.
2. Train using four parts.
3. Validate using the remaining part.
4. Repeat until every part has been used for validation.
5. Calculate the average score.

Example:

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    model_pipeline,
    X,
    y,
    cv=5,
    scoring="accuracy"
)
```

Using a pipeline ensures preprocessing is fitted separately inside each training fold.

## 16. Hyperparameter Tuning with GridSearchCV

Hyperparameters are settings that we choose before model training.

For example, a Decision Tree has a setting called `max_depth`.

GridSearchCV tries different values and finds the best combination.

Example:

```python
from sklearn.model_selection import GridSearchCV

params = {
    "model__max_depth": [2, 3, 5, 7]
}
```

Why `model__max_depth`?

Because `model` is the name of our model step inside the pipeline.

The double underscore `__` is used to access parameters inside pipeline steps.

## 17. Visualizing a Pipeline

Scikit-learn can display a pipeline visually in a notebook.

```python
from sklearn import set_config

set_config(display="diagram")
model_pipeline
```

This helps us understand the order of the steps.

## 18. Important Interview Questions

**Q1. What is a pipeline?**

A pipeline connects multiple preprocessing and machine learning steps into one workflow.

**Q2. Why do we use ColumnTransformer?**

To apply different transformations to different columns.

**Q3. What is the difference between Pipeline and ColumnTransformer?**

Pipeline connects steps in order. ColumnTransformer applies different transformations to selected columns.

**Q4. How does a pipeline help prevent data leakage?**

It fits preprocessing steps on training data inside the training process instead of using information from the test set.

**Q5. Why save the complete pipeline?**

So new data receives the same preprocessing before prediction.

**Q6. What is the difference between fit and transform?**

Fit learns the required information. Transform applies the learned changes.

## 19. Quick Revision

- Pipeline = Connects multiple steps.
- ColumnTransformer = Applies different transformations to different columns.
- SimpleImputer = Fills missing values.
- OneHotEncoder = Converts categories into numerical columns.
- StandardScaler = Scales numerical features.
- fit() = Learns and trains.
- transform() = Applies transformations.
- make_pipeline() = Creates a pipeline with automatic step names.
- Cross-validation = Tests performance across different data splits.
- GridSearchCV = Searches for good hyperparameter values.
- Joblib = Saves and loads trained pipelines.

**Main Lesson:** A machine learning pipeline makes preprocessing, training, testing, and deployment more consistent and easier to manage.
