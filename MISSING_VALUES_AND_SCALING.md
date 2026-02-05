# Handling Missing Values & Feature Scaling - Simple Guide

## Part 1: Handling Missing Values

### The Problem

Real-world data is messy. Sometimes values are missing:

```
Customer  Age  Income  TransactionCount  FraudHistory
1         25   50000   10                0
2         30   ?       15                0
3         ?    60000   ?                 1
4         45   75000   20                0
5         35   ?       12                ?
```

**Machine learning models can't handle "?" or empty values. They crash!**

---

## Two Main Strategies

### 1. Imputation (Fill Missing Values)
### 2. Removal (Delete Rows/Columns)

---

## Strategy 1: Imputation (Filling Missing Values)

### Method A: Mean Imputation (For Numerical Data)

**How It Works**: Replace missing values with the average of that column.

**Example:**
```
Income: [50000, ?, 60000, 75000, ?]
Mean = (50000 + 60000 + 75000) / 3 = 61,667

After Imputation:
Income: [50000, 61667, 60000, 75000, 61667]
```

**Python Code:**
```python
import pandas as pd
from sklearn.impute import SimpleImputer

df = pd.DataFrame({
    'Income': [50000, None, 60000, 75000, None]
})

# Create imputer
imputer = SimpleImputer(strategy='mean')

# Fill missing values
df['Income'] = imputer.fit_transform(df[['Income']])

print(df)
# Output: [50000, 61667, 60000, 75000, 61667]
```

**When to Use:**
- ✓ Data is normally distributed (bell curve)
- ✓ Few missing values (<5%)
- ✓ Missing values are random

**Pros:**
- Simple and fast
- Keeps all data
- Works well for most cases

**Cons:**
- Reduces variance (makes data less diverse)
- Can distort relationships
- Not good if many values are missing

---

### Method B: Median Imputation (For Skewed Data)

**How It Works**: Replace missing values with the middle value.

**Example:**
```
TransactionAmount: [10, 20, 30, ?, 1000, ?]
Sorted: [10, 20, 30, 1000]
Median = (20 + 30) / 2 = 25

After Imputation:
TransactionAmount: [10, 20, 30, 25, 1000, 25]
```

**Why Better Than Mean?**
- Mean = (10+20+30+1000)/4 = 265 (too high because of outlier 1000!)
- Median = 25 (not affected by outlier)

**Python Code:**
```python
imputer = SimpleImputer(strategy='median')
df['Amount'] = imputer.fit_transform(df[['Amount']])
```

**When to Use:**
- ✓ Data has outliers
- ✓ Data is skewed (not bell curve)
- ✓ Transaction amounts, prices, income

---

### Method C: Mode Imputation (For Categorical Data)

**How It Works**: Replace missing values with the most common category.

**Example:**
```
ChannelId: [Mobile, Web, ?, Mobile, Mobile, ?]
Most common = Mobile (appears 3 times)

After Imputation:
ChannelId: [Mobile, Web, Mobile, Mobile, Mobile, Mobile]
```

**Python Code:**
```python
imputer = SimpleImputer(strategy='most_frequent')
df['ChannelId'] = imputer.fit_transform(df[['ChannelId']])
```

**When to Use:**
- ✓ Categorical data (text categories)
- ✓ One category dominates

---

### Method D: Forward Fill / Backward Fill (For Time Series)

**How It Works**: Use previous or next value to fill missing.

**Example:**
```
Date        Amount
2024-01-01  100
2024-01-02  ?      → Fill with 100 (forward fill)
2024-01-03  ?      → Fill with 100 (forward fill)
2024-01-04  150
```

**Python Code:**
```python
df['Amount'].fillna(method='ffill')  # Forward fill
df['Amount'].fillna(method='bfill')  # Backward fill
```

**When to Use:**
- ✓ Time series data
- ✓ Values change slowly over time

---

### Method E: KNN Imputation (Advanced)

**How It Works**: Find similar customers and use their values.

**Example:**
```
Customer  Age  Income  TransactionCount
1         25   50000   10
2         30   ?       15        ← Missing income
3         28   55000   12        ← Similar to Customer 2
4         45   75000   20
5         27   52000   11        ← Similar to Customer 2

Customer 2's income ≈ Average of similar customers (3 & 5)
= (55000 + 52000) / 2 = 53,500
```

**Python Code:**
```python
from sklearn.impute import KNNImputer

imputer = KNNImputer(n_neighbors=3)
df_imputed = imputer.fit_transform(df)
```

**When to Use:**
- ✓ Features are related
- ✓ Want more accurate imputation
- ✓ Have enough data

**Pros:**
- More accurate than mean/median
- Considers relationships between features

**Cons:**
- Slower
- Needs more data

---

## Strategy 2: Removal (Deleting Data)

### Method A: Remove Rows (Listwise Deletion)

**How It Works**: Delete entire row if any value is missing.

**Example:**
```
Before:
Customer  Age  Income  TransactionCount
1         25   50000   10
2         30   ?       15        ← Delete this row
3         ?    60000   ?         ← Delete this row
4         45   75000   20
5         35   ?       12        ← Delete this row

After:
Customer  Age  Income  TransactionCount
1         25   50000   10
4         45   75000   20
```

**Python Code:**
```python
df_clean = df.dropna()  # Remove all rows with any missing value
```

**When to Use:**
- ✓ Very few missing values (<5% of rows)
- ✓ Have lots of data
- ✓ Missing values are random

**Pros:**
- Simple
- No assumptions made
- Clean data

**Cons:**
- Lose data (can lose a lot!)
- Might lose important patterns
- Reduces sample size

---

### Method B: Remove Columns (Feature Deletion)

**How It Works**: Delete entire column if too many values are missing.

**Example:**
```
Before:
Customer  Age  Income  PhoneNumber  TransactionCount
1         25   50000   ?            10
2         30   60000   ?            15
3         35   55000   ?            12
4         45   75000   ?            20
                       ↑
              80% missing - delete this column!

After:
Customer  Age  Income  TransactionCount
1         25   50000   10
2         30   60000   15
3         35   55000   12
4         45   75000   20
```

**Python Code:**
```python
# Remove columns with >50% missing values
threshold = 0.5
df_clean = df.dropna(thresh=len(df) * threshold, axis=1)
```

**When to Use:**
- ✓ Column has >50% missing values
- ✓ Feature is not important
- ✓ Can't reliably impute

---

## Decision Tree: Which Method to Use?

```
How many values are missing?
│
├─ < 5% missing → Imputation (any method)
│
├─ 5-30% missing → Check data type
│   │
│   ├─ Numerical + Normal distribution → Mean Imputation
│   ├─ Numerical + Skewed/Outliers → Median Imputation
│   ├─ Categorical → Mode Imputation
│   └─ Related features → KNN Imputation
│
├─ 30-50% missing → KNN Imputation or Remove Column
│
└─ > 50% missing → Remove Column
```

---

## Real Example from Your Credit Scoring Project

### Scenario: Missing Transaction Data

```python
import pandas as pd
import numpy as np

# Your data with missing values
df = pd.DataFrame({
    'CustomerId': [1, 2, 3, 4, 5],
    'Amount': [100, np.nan, 150, 200, np.nan],
    'TransactionCount': [5, 10, np.nan, 15, 20],
    'ChannelId': ['Mobile', 'Web', np.nan, 'Mobile', 'iOS'],
    'FraudResult': [0, 1, 0, np.nan, 1]
})

print("Missing values per column:")
print(df.isnull().sum())
```

**Output:**
```
Amount              2 missing (40%)
TransactionCount    1 missing (20%)
ChannelId           1 missing (20%)
FraudResult         1 missing (20%)
```

### Solution:

```python
from sklearn.impute import SimpleImputer

# 1. Amount: Numerical, might have outliers → Use Median
amount_imputer = SimpleImputer(strategy='median')
df['Amount'] = amount_imputer.fit_transform(df[['Amount']])

# 2. TransactionCount: Numerical, normal → Use Mean
count_imputer = SimpleImputer(strategy='mean')
df['TransactionCount'] = count_imputer.fit_transform(df[['TransactionCount']])

# 3. ChannelId: Categorical → Use Mode
channel_imputer = SimpleImputer(strategy='most_frequent')
df['ChannelId'] = channel_imputer.fit_transform(df[['ChannelId']].values.reshape(-1, 1))

# 4. FraudResult: Binary, critical → Remove row (can't guess fraud!)
df = df.dropna(subset=['FraudResult'])

print("After handling missing values:")
print(df)
```

---

## Part 2: Normalize/Standardize Numerical Features

### The Problem

Features have different scales:

```
Customer  Age  Income   TransactionCount
1         25   50000    10
2         30   60000    15
3         35   75000    20
          ↓      ↓       ↓
       0-100  0-100K   0-1000
```

**Income dominates** because its numbers are much larger!

**Models think Income is more important just because numbers are bigger (WRONG!)**

---

## Two Main Techniques

### 1. Normalization (Min-Max Scaling)
### 2. Standardization (Z-Score Scaling)

---

## Technique 1: Normalization (Scale to [0, 1])

### How It Works
Transform all values to range between 0 and 1.

**Formula:**
```
Normalized Value = (X - Min) / (Max - Min)
```

### Example: Age

```
Original Age: [25, 30, 35, 40, 45]
Min = 25, Max = 45

Customer 1: (25 - 25) / (45 - 25) = 0 / 20 = 0.00
Customer 2: (30 - 25) / (45 - 25) = 5 / 20 = 0.25
Customer 3: (35 - 25) / (45 - 25) = 10 / 20 = 0.50
Customer 4: (40 - 25) / (45 - 25) = 15 / 20 = 0.75
Customer 5: (45 - 25) / (45 - 25) = 20 / 20 = 1.00

Normalized Age: [0.00, 0.25, 0.50, 0.75, 1.00]
```

**Smallest value → 0**
**Largest value → 1**
**Everything else → Between 0 and 1**

### Python Code:
```python
from sklearn.preprocessing import MinMaxScaler

df = pd.DataFrame({
    'Age': [25, 30, 35, 40, 45],
    'Income': [50000, 60000, 70000, 80000, 90000]
})

scaler = MinMaxScaler()
df_normalized = pd.DataFrame(
    scaler.fit_transform(df),
    columns=df.columns
)

print(df_normalized)
```

**Output:**
```
    Age  Income
0  0.00    0.00
1  0.25    0.25
2  0.50    0.50
3  0.75    0.75
4  1.00    1.00
```

### When to Use Normalization:
- ✓ Neural Networks
- ✓ K-Nearest Neighbors (KNN)
- ✓ Image processing
- ✓ When you want bounded range [0, 1]
- ✓ When data doesn't have outliers

### Pros:
- All features on same scale
- Easy to interpret (0 = min, 1 = max)
- Preserves relationships

### Cons:
- Sensitive to outliers
- If new data has values outside original range, can get values > 1 or < 0

---

## Technique 2: Standardization (Z-Score Scaling)

### How It Works
Transform data to have mean = 0 and standard deviation = 1.

**Formula:**
```
Standardized Value = (X - Mean) / Standard Deviation
```

### Example: Income

```
Original Income: [50000, 60000, 70000, 80000, 90000]
Mean = 70000
Standard Deviation = 15811

Customer 1: (50000 - 70000) / 15811 = -1.26
Customer 2: (60000 - 70000) / 15811 = -0.63
Customer 3: (70000 - 70000) / 15811 =  0.00  ← Mean becomes 0
Customer 4: (80000 - 70000) / 15811 =  0.63
Customer 5: (90000 - 70000) / 15811 =  1.26

Standardized Income: [-1.26, -0.63, 0.00, 0.63, 1.26]
```

**Mean value → 0**
**Values below mean → Negative**
**Values above mean → Positive**
**Most values → Between -3 and +3**

### Python Code:
```python
from sklearn.preprocessing import StandardScaler

df = pd.DataFrame({
    'Age': [25, 30, 35, 40, 45],
    'Income': [50000, 60000, 70000, 80000, 90000]
})

scaler = StandardScaler()
df_standardized = pd.DataFrame(
    scaler.fit_transform(df),
    columns=df.columns
)

print(df_standardized)
```

**Output:**
```
       Age    Income
0   -1.41    -1.26
1   -0.71    -0.63
2    0.00     0.00
3    0.71     0.63
4    1.41     1.26
```

### When to Use Standardization:
- ✓ Logistic Regression
- ✓ Linear Regression
- ✓ Support Vector Machines (SVM)
- ✓ Principal Component Analysis (PCA)
- ✓ When data has outliers
- ✓ When data is normally distributed (bell curve)

### Pros:
- Not sensitive to outliers
- Works well with most algorithms
- Handles new data better

### Cons:
- No bounded range (can be any value)
- Harder to interpret

---

## Normalization vs Standardization: Side-by-Side

### Example: Transaction Amounts with Outlier

```
Original: [100, 200, 300, 400, 10000]  ← 10000 is outlier
                                ↑
                            Outlier!
```

### After Normalization:
```
[0.00, 0.01, 0.02, 0.03, 1.00]
      ↑    ↑    ↑    ↑
All squished near 0 because of outlier!
```
**Problem**: Outlier dominates, other values lose distinction

### After Standardization:
```
[-0.67, -0.64, -0.61, -0.58, 2.50]
   ↑      ↑      ↑      ↑      ↑
Better spread, outlier is just +2.5 (not dominating)
```
**Better**: Outlier doesn't squish other values

---

## Comparison Table

| Aspect | Normalization | Standardization |
|--------|--------------|-----------------|
| **Range** | [0, 1] | Unbounded (usually -3 to +3) |
| **Formula** | (X - Min) / (Max - Min) | (X - Mean) / Std Dev |
| **Mean** | Not necessarily 0 | Always 0 |
| **Std Dev** | Not necessarily 1 | Always 1 |
| **Outliers** | Very sensitive ❌ | Less sensitive ✓ |
| **Best For** | Neural Networks, KNN | Linear models, SVM |
| **Interpretation** | 0=min, 1=max | 0=average, ±1=typical |

---

## Real Example from Your Credit Scoring Project

### Your Data:
```python
df = pd.DataFrame({
    'CustomerId': [1, 2, 3, 4, 5],
    'Age': [25, 30, 35, 40, 45],
    'Income': [50000, 60000, 70000, 80000, 90000],
    'TransactionCount': [5, 10, 15, 20, 25],
    'Amount': [100, 200, 300, 400, 500]
})
```

### Before Scaling:
```
Different scales:
Age:              25 - 45
Income:           50000 - 90000  ← Dominates!
TransactionCount: 5 - 25
Amount:           100 - 500
```

### Solution: Standardize All Features

```python
from sklearn.preprocessing import StandardScaler

# Select numerical columns
numerical_cols = ['Age', 'Income', 'TransactionCount', 'Amount']

# Create scaler
scaler = StandardScaler()

# Fit and transform
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

print(df)
```

### After Scaling:
```
All features now have:
- Mean = 0
- Std Dev = 1
- Similar scale

Age:              -1.41 to 1.41
Income:           -1.41 to 1.41
TransactionCount: -1.41 to 1.41
Amount:           -1.41 to 1.41
```

**Now all features are equally important to the model!**

---

## When to Use Each in Your Project

### Use Normalization [0, 1] for:
- ✓ Neural Networks (if you build one)
- ✓ Features that must be positive
- ✓ When you want interpretable scale

### Use Standardization (Mean=0, Std=1) for:
- ✓ **Logistic Regression** (your main model!)
- ✓ **Random Forest** (works with both, but standardization is safer)
- ✓ **Gradient Boosting** (works with both)
- ✓ When you have outliers (transaction amounts often have outliers)

**Recommendation for your credit scoring project: Use Standardization**

---

## Complete Workflow Example

```python
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. Load data
df = pd.read_csv('transactions.csv')

# 2. Handle missing values
# Numerical features: Use median (robust to outliers)
num_imputer = SimpleImputer(strategy='median')
df[['Amount', 'TransactionCount']] = num_imputer.fit_transform(
    df[['Amount', 'TransactionCount']]
)

# Categorical features: Use mode
cat_imputer = SimpleImputer(strategy='most_frequent')
df[['ChannelId']] = cat_imputer.fit_transform(df[['ChannelId']])

# 3. Standardize numerical features
scaler = StandardScaler()
df[['Amount', 'TransactionCount', 'Age', 'Income']] = scaler.fit_transform(
    df[['Amount', 'TransactionCount', 'Age', 'Income']]
)

# 4. Now ready for modeling!
print("Data is clean and scaled!")
print(df.head())
```

---

## Key Takeaways

### Missing Values:
- **< 5% missing**: Impute with mean/median/mode
- **5-30% missing**: Use KNN imputation
- **> 50% missing**: Remove column
- **Critical features** (like FraudResult): Remove row, don't guess

### Scaling:
- **Always scale** before modeling (except tree-based models)
- **Normalization**: Use for bounded range [0,1], neural networks
- **Standardization**: Use for linear models, when you have outliers
- **For your project**: Use Standardization with Logistic Regression

### Order Matters:
1. Handle missing values FIRST
2. Then scale features
3. Then train model

**Never scale before imputation - it messes up the statistics!**
