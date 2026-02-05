# Python Libraries Used in Credit Scoring Project

## Overview
This document explains each library in `requirements.txt`, what it does, and where we used it throughout the project tasks.

---

## 1. pandas

### What It Is
**pandas** is a powerful data manipulation and analysis library. It provides data structures like DataFrame (think Excel spreadsheet in Python) and Series (single column of data).

### What It Does
- Load data from CSV, Excel, databases
- Clean and transform data
- Filter, sort, and group data
- Handle missing values
- Merge and join datasets
- Aggregate and summarize data

### Where We Used It in This Project

#### **Task 1: Understanding Credit Risk**
- Loading the transaction dataset from CSV files
- Initial data inspection (`df.head()`, `df.info()`, `df.describe()`)

#### **Task 2: Exploratory Data Analysis**
- **Data Overview**: `df.shape`, `df.dtypes`, `df.columns`
- **Summary Statistics**: `df.describe()` for Amount, TransactionCount
- **Missing Values**: `df.isnull().sum()`, `df.isna()`
- **Grouping Data**: `df.groupby(['ChannelId', 'FraudResult']).size()`
- **Filtering**: `df[df['FraudResult'] == 1]` for fraud analysis
- **Calculating Percentages**: Fraud rate by channel

#### **Task 3: Feature Engineering**
- **Aggregate Features**: `df.groupby('CustomerId').agg({'Amount': ['sum', 'mean', 'std', 'count']})`
- **Time Extraction**: `pd.to_datetime()` to parse TransactionStartTime
- **Creating New Columns**: `df['TransactionHour'] = df['TransactionStartTime'].dt.hour`
- **Handling Missing Values**: `df.fillna()`, `df.dropna()`
- **Merging**: Combining customer-level features with transaction data

#### **Task 4: Default Estimator & WoE Binning**
- **RFMS Calculation**: Grouping and aggregating customer behavior
- **Binning**: `pd.cut()` or `pd.qcut()` for creating bins
- **Good/Bad Labels**: Creating binary target variable

#### **Task 5: Modeling**
- **Train-Test Split**: Preparing X (features) and y (target) DataFrames
- **Feature Selection**: Selecting columns for modeling
- **Results Analysis**: Creating DataFrames of predictions and actual values

#### **Task 6: API**
- **Input Processing**: Converting API JSON requests to pandas DataFrame
- **Prediction Output**: Formatting results as DataFrame before returning JSON

**Example Code:**
```python
import pandas as pd
df = pd.read_csv('data.csv')
customer_features = df.groupby('CustomerId').agg({
    'Amount': ['sum', 'mean', 'std', 'count']
})
```

---

## 2. numpy

### What It Is
**numpy** (Numerical Python) is the fundamental library for numerical computing in Python. It provides support for arrays, matrices, and mathematical functions.

### What It Does
- Fast array operations
- Mathematical functions (mean, std, log, exp, sqrt)
- Linear algebra operations
- Random number generation
- Array reshaping and manipulation

### Where We Used It in This Project

#### **Task 2: Exploratory Data Analysis**
- **Statistical Calculations**: `np.mean()`, `np.median()`, `np.std()`
- **Percentiles**: `np.percentile(df['Amount'], [25, 50, 75])`
- **Outlier Detection**: Using `np.quantile()` for IQR method

#### **Task 3: Feature Engineering**
- **Normalization**: `(x - np.min(x)) / (np.max(x) - np.min(x))`
- **Standardization**: `(x - np.mean(x)) / np.std(x)`
- **Log Transformation**: `np.log1p(df['Amount'])` for skewed distributions
- **Array Operations**: Fast calculations on large datasets
- **Missing Value Handling**: `np.nan` for representing missing data

#### **Task 4: Default Estimator & WoE Binning**
- **WoE Calculation**: `np.log(good_rate / bad_rate)`
- **Mathematical Operations**: Computing RFMS scores
- **Threshold Setting**: Using numpy arrays for boundary calculations

#### **Task 5: Modeling**
- **Array Conversion**: Converting pandas DataFrames to numpy arrays for sklearn
- **Matrix Operations**: Used internally by machine learning algorithms
- **Random Seeds**: `np.random.seed(42)` for reproducibility
- **Probability Calculations**: Working with prediction probabilities

**Example Code:**
```python
import numpy as np
# Standardization
standardized = (df['Amount'] - np.mean(df['Amount'])) / np.std(df['Amount'])
# Log transformation for skewed data
df['Amount_log'] = np.log1p(df['Amount'])
```

---

## 3. matplotlib

### What It Is
**matplotlib** is the foundational plotting library in Python. It creates static, animated, and interactive visualizations.

### What It Does
- Create line plots, scatter plots, bar charts, histograms
- Customize plot appearance (colors, labels, titles, legends)
- Create subplots and multi-panel figures
- Save plots as images (PNG, PDF, SVG)

### Where We Used It in This Project

#### **Task 2: Exploratory Data Analysis**
- **Distribution Plots**: Histograms of Amount distribution
  ```python
  plt.hist(df['Amount'], bins=50)
  plt.xlabel('Transaction Amount')
  plt.ylabel('Frequency')
  plt.title('Distribution of Transaction Amounts')
  ```
- **Box Plots**: Identifying outliers in numerical features
- **Line Plots**: Time series analysis of transactions
- **Scatter Plots**: Relationship between features
- **Bar Charts**: Fraud counts by channel
- **Subplots**: Multiple visualizations in one figure
  ```python
  fig, axes = plt.subplots(2, 2, figsize=(12, 10))
  ```

#### **Task 3: Feature Engineering**
- **Before/After Comparison**: Visualizing distributions before and after transformation
- **Feature Distributions**: Checking normality after standardization

#### **Task 4: Default Estimator & WoE Binning**
- **RFMS Visualization**: Scatter plots in RFMS space
- **WoE Plots**: Visualizing Weight of Evidence by bins

#### **Task 5: Modeling**
- **ROC Curves**: Plotting True Positive Rate vs False Positive Rate
- **Confusion Matrix Heatmap**: Visualizing model predictions
- **Feature Importance**: Bar charts of important features

**Example Code:**
```python
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.hist(df['Amount'], bins=50, edgecolor='black')
plt.xlabel('Amount')
plt.ylabel('Frequency')
plt.title('Transaction Amount Distribution')
plt.show()
```

---

## 4. seaborn

### What It Is
**seaborn** is a statistical data visualization library built on top of matplotlib. It provides a high-level interface for creating attractive and informative statistical graphics.

### What It Does
- Create beautiful statistical plots with less code
- Built-in themes and color palettes
- Specialized plots: heatmaps, violin plots, pair plots
- Automatic handling of pandas DataFrames
- Better default aesthetics than matplotlib

### Where We Used It in This Project

#### **Task 2: Exploratory Data Analysis**
- **Correlation Heatmap**: 
  ```python
  sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
  ```
- **Distribution Plots**: `sns.histplot()`, `sns.kdeplot()` for Amount distribution
- **Box Plots**: `sns.boxplot()` for outlier detection by category
- **Count Plots**: `sns.countplot()` for categorical feature distribution
- **Violin Plots**: `sns.violinplot()` for distribution comparison
- **Pair Plots**: `sns.pairplot()` for multivariate relationships
- **Bar Plots**: `sns.barplot()` for fraud by channel with error bars

**Example Code:**
```python
import seaborn as sns
# Correlation heatmap
sns.heatmap(df[numerical_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Feature Correlation Matrix')

# Fraud by channel
sns.countplot(data=df, x='ChannelId', hue='FraudResult')
plt.title('Fraudulent vs Non-Fraudulent Transactions by Channel')
```

#### **Task 3: Feature Engineering**
- **Distribution Comparison**: Before/after feature transformation

#### **Task 5: Modeling**
- **Confusion Matrix**: `sns.heatmap()` for confusion matrix visualization
- **Model Comparison**: Bar plots comparing model performance metrics

---

## 5. scikit-learn (sklearn)

### What It Is
**scikit-learn** is the most popular machine learning library in Python. It provides simple and efficient tools for data mining and data analysis.

### What It Does
- Machine learning algorithms (classification, regression, clustering)
- Data preprocessing (scaling, encoding, imputation)
- Model evaluation (metrics, cross-validation)
- Feature selection and dimensionality reduction
- Pipeline creation for workflow automation

### Where We Used It in This Project

#### **Task 3: Feature Engineering**
- **Encoding Categorical Variables**:
  ```python
  from sklearn.preprocessing import LabelEncoder, OneHotEncoder
  encoder = LabelEncoder()
  df['ChannelId_encoded'] = encoder.fit_transform(df['ChannelId'])
  ```
- **Scaling Features**:
  ```python
  from sklearn.preprocessing import StandardScaler, MinMaxScaler
  scaler = StandardScaler()
  df[['Amount_scaled']] = scaler.fit_transform(df[['Amount']])
  ```
- **Imputation**:
  ```python
  from sklearn.impute import SimpleImputer, KNNImputer
  imputer = SimpleImputer(strategy='mean')
  df_imputed = imputer.fit_transform(df)
  ```

#### **Task 5: Modeling**
- **Train-Test Split**:
  ```python
  from sklearn.model_selection import train_test_split
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
  ```
- **Models**:
  ```python
  from sklearn.linear_model import LogisticRegression
  from sklearn.tree import DecisionTreeClassifier
  from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
  
  model = LogisticRegression()
  model.fit(X_train, y_train)
  predictions = model.predict(X_test)
  ```
- **Hyperparameter Tuning**:
  ```python
  from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
  grid_search = GridSearchCV(model, param_grid, cv=5)
  grid_search.fit(X_train, y_train)
  ```
- **Evaluation Metrics**:
  ```python
  from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
  
  accuracy = accuracy_score(y_test, predictions)
  precision = precision_score(y_test, predictions)
  recall = recall_score(y_test, predictions)
  f1 = f1_score(y_test, predictions)
  roc_auc = roc_auc_score(y_test, probabilities)
  ```
- **Cross-Validation**:
  ```python
  from sklearn.model_selection import cross_val_score
  scores = cross_val_score(model, X, y, cv=5)
  ```

#### **Task 6: API**
- **Model Persistence**:
  ```python
  import pickle
  # or from sklearn.externals import joblib
  pickle.dump(model, open('model.pkl', 'wb'))
  loaded_model = pickle.load(open('model.pkl', 'rb'))
  ```

---

## 6. statsmodels

### What It Is
**statsmodels** is a library for statistical modeling and econometrics. It provides classes and functions for statistical tests, data exploration, and estimation of statistical models.

### What It Does
- Statistical tests (t-tests, chi-square, ANOVA)
- Regression analysis (OLS, GLM, Logistic Regression)
- Time series analysis
- Statistical summaries with p-values and confidence intervals
- More detailed statistical output than scikit-learn

### Where We Used It in This Project

#### **Task 2: Exploratory Data Analysis**
- **Statistical Tests**: Testing relationships between variables
  ```python
  from statsmodels.stats.proportion import proportions_ztest
  # Testing if fraud rates differ significantly between channels
  ```
- **Correlation Tests**: Checking statistical significance of correlations

#### **Task 4: Default Estimator & WoE Binning**
- **Logistic Regression with Statistics**:
  ```python
  import statsmodels.api as sm
  logit_model = sm.Logit(y, X)
  result = logit_model.fit()
  print(result.summary())  # Detailed statistical output with p-values
  ```

#### **Task 5: Modeling**
- **Model Diagnostics**: Getting detailed statistical summaries
- **Coefficient Interpretation**: Understanding feature importance with p-values
- **Odds Ratios**: Converting logistic regression coefficients to odds ratios for credit scoring

**Example Code:**
```python
import statsmodels.api as sm
X_with_const = sm.add_constant(X)
logit = sm.Logit(y, X_with_const)
result = logit.fit()
print(result.summary())  # Shows coefficients, p-values, confidence intervals
```

**Why Use Both sklearn and statsmodels?**
- **sklearn**: Better for prediction, cross-validation, and production deployment
- **statsmodels**: Better for statistical inference, hypothesis testing, and understanding relationships

---

## 7. tqdm

### What It Is
**tqdm** is a progress bar library. It shows a smart progress meter for loops and long-running operations.

### What It Does
- Display progress bars for loops
- Show estimated time remaining
- Track iteration speed
- Works with pandas, numpy, and regular Python loops

### Where We Used It in This Project

#### **Task 2: Exploratory Data Analysis**
- **Large Dataset Processing**: When analyzing millions of transactions
  ```python
  from tqdm import tqdm
  for customer_id in tqdm(customer_ids):
      # Process each customer
      analyze_customer(customer_id)
  ```

#### **Task 3: Feature Engineering**
- **Feature Creation Loops**: When creating features for many customers
  ```python
  from tqdm import tqdm
  tqdm.pandas()  # Enable progress bar for pandas operations
  df['new_feature'] = df.progress_apply(lambda row: complex_function(row), axis=1)
  ```
- **Batch Processing**: When processing data in chunks

#### **Task 4: Default Estimator & WoE Binning**
- **WoE Calculation**: When calculating WoE for many features and bins
  ```python
  for feature in tqdm(features, desc="Calculating WoE"):
      woe_values = calculate_woe(df, feature)
  ```

#### **Task 5: Modeling**
- **Hyperparameter Tuning**: Showing progress during grid search
- **Cross-Validation**: Tracking progress through CV folds
- **Model Training**: Monitoring training progress for multiple models

**Example Code:**
```python
from tqdm import tqdm
import time

# Simple loop with progress bar
for i in tqdm(range(1000), desc="Processing"):
    # Your code here
    time.sleep(0.01)

# Pandas integration
from tqdm import tqdm
tqdm.pandas()
df['processed'] = df['column'].progress_apply(lambda x: expensive_function(x))
```

**Why It's Important:**
- **User Experience**: Know how long operations will take
- **Debugging**: Identify slow operations
- **Patience**: Don't wonder if code is frozen or still running

---

## Summary Table

| Library | Primary Purpose | Main Tasks Used |
|---------|----------------|-----------------|
| **pandas** | Data manipulation & analysis | All tasks - data loading, cleaning, transformation, aggregation |
| **numpy** | Numerical computing | Tasks 2-5 - calculations, array operations, transformations |
| **matplotlib** | Basic plotting | Tasks 2, 4, 5 - histograms, line plots, scatter plots, ROC curves |
| **seaborn** | Statistical visualization | Tasks 2, 5 - heatmaps, distribution plots, correlation analysis |
| **scikit-learn** | Machine learning | Tasks 3, 5, 6 - preprocessing, modeling, evaluation, deployment |
| **statsmodels** | Statistical modeling | Tasks 2, 4, 5 - statistical tests, detailed regression analysis |
| **tqdm** | Progress tracking | Tasks 2-5 - monitoring long-running operations |

---

## Installation

To install all these libraries, run:
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels tqdm
```

---

## Library Dependencies

These libraries work together:
- **seaborn** uses **matplotlib** for plotting
- **pandas** uses **numpy** for underlying array operations
- **scikit-learn** uses **numpy** for computations
- **statsmodels** uses **pandas** for data handling
- **tqdm** integrates with **pandas** for progress bars

This is why the order of installation doesn't usually matter - pip handles dependencies automatically.
