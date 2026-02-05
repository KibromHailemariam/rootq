# Task 5: Modeling - Complete Explanation

## What is Task 5?

**Task 5 is where you teach the computer to predict if a customer will pay back their loan or not.**

Think of it like teaching a student for an exam:
- You show them practice questions with answers (training)
- They learn patterns from those examples
- Then they take the real exam with new questions (testing)

---

## The Big Picture

### What You Have Before Task 5:
```
From Task 3: Clean features (X)
  - Total spent: $450
  - Transaction count: 10
  - Fraud history: 0
  - Days since last purchase: 5

From Task 4: Labels (y)
  - Good customer (0) or Bad customer (1)
```

### What You Want:
```
A trained model that can predict:
  New customer Sarah → 85% chance she's GOOD → APPROVE loan ✓
  New customer Mike → 70% chance he's BAD → DENY loan ✗
```

---

## Step 1: Split the Data (Train-Test Split)

### Why Split?

**Analogy:** You can't test students with the same questions you taught them. They'll just memorize answers, not actually learn!

### How It Works:

**Your Data (1000 customers):**
```
Split into:
- Training Set: 800 customers (80%)
- Testing Set: 200 customers (20%)
```

**Training Set:** Model learns from these
**Testing Set:** Model has never seen these - used to check if it really learned

### Python Code:
```python
from sklearn.model_selection import train_test_split

# X = features (what we know about customers)
# y = labels (good or bad)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,    # 20% for testing
    random_state=42   # Makes results reproducible
)

print(f"Training: {len(X_train)} customers")  # 800
print(f"Testing: {len(X_test)} customers")    # 200
```

### Visual:
```
Total Data (1000 customers)
│
├─ Training (800) → Model learns from these
│   Customer 1: Features + Label "Good"
│   Customer 2: Features + Label "Bad"
│   Customer 3: Features + Label "Good"
│   ...
│
└─ Testing (200) → Model tested on these (never seen before!)
    Customer 801: Features + Label "Good"
    Customer 802: Features + Label "Bad"
    ...
```

---

## Step 2: Choose Models

### Why Multiple Models?

**Analogy:** Different students learn differently. Some prefer textbooks, others prefer videos. Similarly, different algorithms learn patterns differently.

### The 4 Models You Use:

---

### Model 1: Logistic Regression (The Simple One)

**What It Is:** Draws a straight line to separate good customers from bad customers.

**How It Works:**
```
Imagine a graph:
X-axis: Transaction Count
Y-axis: Total Spent

Good customers (●): High transaction count, high spending
Bad customers (✗): Low transaction count, low spending

Logistic Regression draws a line:
                    
    High  ●  ●  ●  |
Spending  ●  ●  ● | ← Line separates good from bad
          ●  ●  ● |
    Low   | ✗  ✗  ✗
          | ✗  ✗  ✗
          |________
         Low  →  High
      Transaction Count

Above line = Good
Below line = Bad
```

**Python Code:**
```python
from sklearn.linear_model import LogisticRegression

# Create model
model = LogisticRegression()

# Train (learn from training data)
model.fit(X_train, y_train)

# Predict on test data
predictions = model.predict(X_test)
```

**Pros:**
- ✓ Fast and simple
- ✓ Easy to explain to bank managers
- ✓ Shows which features matter most
- ✓ Good for regulatory compliance

**Cons:**
- ✗ Only works if data can be separated by a line
- ✗ Can't capture complex patterns

**When to Use:** When you need explainability and simplicity

---

### Model 2: Decision Tree (The Flowchart)

**What It Is:** A series of yes/no questions, like a flowchart.

**How It Works:**
```
                Start
                  |
        Transaction Count > 10?
              /        \
            Yes         No
            /            \
    Fraud History = 0?   BAD (✗)
        /        \
      Yes         No
      /            \
  GOOD (●)      BAD (✗)
```

**Real Example:**
```
New Customer: Transaction Count = 15, Fraud = 0

Step 1: Transaction Count > 10? → YES → Go left
Step 2: Fraud History = 0? → YES → Go left
Result: GOOD ✓
```

**Python Code:**
```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

**Pros:**
- ✓ Easy to visualize and understand
- ✓ Handles non-linear patterns
- ✓ No need to scale features
- ✓ Shows decision logic clearly

**Cons:**
- ✗ Can overfit (memorize training data)
- ✗ Unstable (small data change = different tree)
- ✗ Not as accurate as ensemble methods

**When to Use:** When you need visual explanation of decisions

---

### Model 3: Random Forest (The Committee)

**What It Is:** Creates many decision trees and lets them vote.

**How It Works:**
```
New Customer: Sarah

Tree 1: "I think GOOD" (●)
Tree 2: "I think GOOD" (●)
Tree 3: "I think BAD" (✗)
Tree 4: "I think GOOD" (●)
Tree 5: "I think GOOD" (●)
...
Tree 100: "I think GOOD" (●)

Vote: 85 say GOOD, 15 say BAD
Result: GOOD (85% confidence) ✓
```

**Why Better Than Single Tree?**
- One tree might make mistakes
- 100 trees voting together = more reliable
- Like asking 100 doctors instead of 1

**Python Code:**
```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,  # 100 trees
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

**Pros:**
- ✓ Very accurate
- ✓ Handles complex patterns
- ✓ Reduces overfitting
- ✓ Shows feature importance
- ✓ Robust to outliers

**Cons:**
- ✗ Slower than single tree
- ✗ Harder to explain (100 trees!)
- ✗ Uses more memory

**When to Use:** When you want high accuracy and can sacrifice some explainability

---

### Model 4: Gradient Boosting (The Iterative Learner)

**What It Is:** Builds trees one at a time, each fixing mistakes of the previous one.

**How It Works:**
```
Round 1: Build Tree 1
  Predicts: Customer 1 = Good ✓, Customer 2 = Bad ✗ (wrong!)
  
Round 2: Build Tree 2 to fix Tree 1's mistakes
  Focuses on Customer 2 (the mistake)
  Now predicts Customer 2 correctly ✓
  
Round 3: Build Tree 3 to fix remaining mistakes
  ...
  
Round 100: Final model = Tree 1 + Tree 2 + ... + Tree 100
```

**Analogy:** Like a student taking practice tests:
- Test 1: Gets 70% correct
- Studies mistakes
- Test 2: Gets 80% correct
- Studies new mistakes
- Test 3: Gets 90% correct
- Keeps improving!

**Python Code:**
```python
from sklearn.ensemble import GradientBoostingClassifier

model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

**Pros:**
- ✓ Usually most accurate
- ✓ Handles complex patterns
- ✓ Good with imbalanced data
- ✓ Industry standard for competitions

**Cons:**
- ✗ Slowest to train
- ✗ Can overfit if not tuned properly
- ✗ Hardest to explain

**When to Use:** When you need maximum accuracy

---

## Step 3: Hyperparameter Tuning

### What Are Hyperparameters?

**Settings you adjust before training the model.**

**Analogy:** Like adjusting oven temperature and cooking time for a recipe.

### Example Hyperparameters:

**Random Forest:**
- `n_estimators`: How many trees? (50, 100, 200)
- `max_depth`: How deep can each tree grow? (5, 10, 20)
- `min_samples_split`: Minimum samples to split a node (2, 5, 10)

### Two Methods:

---

### Method 1: Grid Search (Try Everything)

**How It Works:** Try every combination and pick the best.

```
Try all combinations:
- n_estimators=50, max_depth=5 → Accuracy: 82%
- n_estimators=50, max_depth=10 → Accuracy: 85%
- n_estimators=100, max_depth=5 → Accuracy: 84%
- n_estimators=100, max_depth=10 → Accuracy: 88% ← Best!
- n_estimators=200, max_depth=5 → Accuracy: 83%
- n_estimators=200, max_depth=10 → Accuracy: 87%

Choose: n_estimators=100, max_depth=10
```

**Python Code:**
```python
from sklearn.model_selection import GridSearchCV

# Define parameter grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 20],
    'min_samples_split': [2, 5, 10]
}

# Create grid search
grid_search = GridSearchCV(
    RandomForestClassifier(),
    param_grid,
    cv=5,  # 5-fold cross-validation
    scoring='accuracy'
)

# Find best parameters
grid_search.fit(X_train, y_train)
print(f"Best parameters: {grid_search.best_params_}")
print(f"Best accuracy: {grid_search.best_score_}")
```

**Pros:** Finds the absolute best combination
**Cons:** Very slow (tries everything)

---

### Method 2: Random Search (Try Random Combinations)

**How It Works:** Randomly try some combinations.

```
Randomly try 10 combinations:
- n_estimators=73, max_depth=8 → Accuracy: 86%
- n_estimators=156, max_depth=12 → Accuracy: 87%
- n_estimators=92, max_depth=6 → Accuracy: 85%
...
Pick the best one found
```

**Python Code:**
```python
from sklearn.model_selection import RandomizedSearchCV

param_distributions = {
    'n_estimators': [50, 100, 150, 200],
    'max_depth': [5, 10, 15, 20],
    'min_samples_split': [2, 5, 10]
}

random_search = RandomizedSearchCV(
    RandomForestClassifier(),
    param_distributions,
    n_iter=10,  # Try 10 random combinations
    cv=5,
    random_state=42
)

random_search.fit(X_train, y_train)
```

**Pros:** Much faster
**Cons:** Might miss the absolute best

---

## Step 4: Model Evaluation (How Good Is It?)

### The Confusion Matrix

**Shows 4 types of predictions:**

```
                    Predicted
                 Good    Bad
Actual  Good  |  TP  |  FN  |
        Bad   |  FP  |  TN  |
```

**Real Example:**
```
Testing on 200 customers:

                    Predicted
                 Good    Bad
Actual  Good  |  80  |  20  |  (100 actual good customers)
        Bad   |  10  |  90  |  (100 actual bad customers)

TP (True Positive): 80 - Correctly predicted Good
TN (True Negative): 90 - Correctly predicted Bad
FP (False Positive): 10 - Predicted Good, actually Bad (DANGER!)
FN (False Negative): 20 - Predicted Bad, actually Good (Lost opportunity)
```

### The 5 Key Metrics:

---

### 1. Accuracy (Overall Correctness)

**Formula:** (Correct Predictions) / (Total Predictions)

```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
         = (80 + 90) / (80 + 90 + 10 + 20)
         = 170 / 200
         = 85%
```

**Meaning:** Model is correct 85% of the time.

**Python Code:**
```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy:.2%}")
```

**When It's Misleading:**
If 95% of customers are good, a dumb model that always predicts "Good" gets 95% accuracy!

---

### 2. Precision (How Reliable Are Positive Predictions?)

**Formula:** (True Positives) / (All Positive Predictions)

```
Precision = TP / (TP + FP)
          = 80 / (80 + 10)
          = 80 / 90
          = 89%
```

**Meaning:** When model says "Good", it's correct 89% of the time.

**Business Impact:** 
- High precision = Few false alarms
- Low precision = Approve many bad customers (lose money!)

**Python Code:**
```python
from sklearn.metrics import precision_score

precision = precision_score(y_test, predictions)
print(f"Precision: {precision:.2%}")
```

---

### 3. Recall (How Many Actual Positives Did We Catch?)

**Formula:** (True Positives) / (All Actual Positives)

```
Recall = TP / (TP + FN)
       = 80 / (80 + 20)
       = 80 / 100
       = 80%
```

**Meaning:** Model catches 80% of good customers.

**Business Impact:**
- High recall = Don't miss good customers
- Low recall = Reject many good customers (lose business!)

**Python Code:**
```python
from sklearn.metrics import recall_score

recall = recall_score(y_test, predictions)
print(f"Recall: {recall:.2%}")
```

---

### 4. F1 Score (Balance Between Precision and Recall)

**Formula:** Harmonic mean of Precision and Recall

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
   = 2 × (0.89 × 0.80) / (0.89 + 0.80)
   = 2 × 0.712 / 1.69
   = 84%
```

**Meaning:** Overall balance between precision and recall.

**When to Use:** When you care about both false positives and false negatives equally.

**Python Code:**
```python
from sklearn.metrics import f1_score

f1 = f1_score(y_test, predictions)
print(f"F1 Score: {f1:.2%}")
```

---

### 5. ROC-AUC (Overall Discrimination Ability)

**What It Is:** Measures how well model separates good from bad customers.

**Range:** 0.5 to 1.0
- 0.5 = Random guessing (coin flip)
- 1.0 = Perfect separation

**Visual:**
```
ROC Curve:

True     |     Perfect (1.0)
Positive |    /
Rate     |   /
         |  /  Your Model (0.85)
         | /
         |/_____ Random (0.5)
           False Positive Rate
```

**Meaning:** 
- AUC = 0.85 means 85% chance model ranks a random good customer higher than a random bad customer

**Python Code:**
```python
from sklearn.metrics import roc_auc_score

# Need probabilities, not just predictions
probabilities = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, probabilities)
print(f"ROC-AUC: {roc_auc:.2%}")
```

---

## Step 5: Compare Models and Choose Best

### Example Results:

```
Model                  Accuracy  Precision  Recall  F1    ROC-AUC
Logistic Regression    82%       85%        78%     81%   0.87
Decision Tree          79%       80%        77%     78%   0.82
Random Forest          88%       90%        86%     88%   0.92  ← Best!
Gradient Boosting      87%       89%        85%     87%   0.91
```

**Winner: Random Forest** (highest scores across all metrics)

### Python Code to Compare:
```python
from sklearn.metrics import classification_report

models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier()
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    results[name] = {
        'Accuracy': accuracy_score(y_test, predictions),
        'Precision': precision_score(y_test, predictions),
        'Recall': recall_score(y_test, predictions),
        'F1': f1_score(y_test, predictions),
        'ROC-AUC': roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    }

# Display results
import pandas as pd
results_df = pd.DataFrame(results).T
print(results_df)
```

---

## Step 6: Save the Best Model

### Why Save?

You spent hours training the model. Don't want to retrain every time!

### Python Code:
```python
import pickle

# Save model
with open('best_model.pkl', 'wb') as file:
    pickle.dump(best_model, file)

# Load model later (Task 6)
with open('best_model.pkl', 'rb') as file:
    loaded_model = pickle.load(file)

# Use loaded model
prediction = loaded_model.predict(new_customer_data)
```

---

## Complete Task 5 Workflow

```python
# Step 1: Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 2: Train Multiple Models
models = {
    'Logistic Regression': LogisticRegression(),
    'Random Forest': RandomForestClassifier(n_estimators=100),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100)
}

# Step 3: Hyperparameter Tuning (Random Forest example)
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, 30]
}
grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)
best_rf = grid_search.best_estimator_

# Step 4: Evaluate
predictions = best_rf.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
print(f"Precision: {precision_score(y_test, predictions):.2%}")
print(f"Recall: {recall_score(y_test, predictions):.2%}")
print(f"F1: {f1_score(y_test, predictions):.2%}")
print(f"ROC-AUC: {roc_auc_score(y_test, best_rf.predict_proba(X_test)[:, 1]):.2%}")

# Step 5: Save Best Model
with open('credit_model.pkl', 'wb') as f:
    pickle.dump(best_rf, f)

print("Model saved! Ready for Task 6 (API deployment)")
```

---

## Real-World Example: Sarah's Prediction

### Sarah's Features:
```python
sarah = {
    'total_spent': 450,
    'transaction_count': 10,
    'fraud_history': 0,
    'days_since_last': 5,
    'avg_amount': 45
}
```

### Model Prediction:
```python
# Convert to format model expects
sarah_features = [[450, 10, 0, 5, 45]]

# Get prediction
prediction = model.predict(sarah_features)
probability = model.predict_proba(sarah_features)

print(f"Prediction: {'Good' if prediction[0] == 0 else 'Bad'}")
print(f"Probability Good: {probability[0][0]:.2%}")
print(f"Probability Bad: {probability[0][1]:.2%}")
```

**Output:**
```
Prediction: Good
Probability Good: 87%
Probability Bad: 13%

Decision: APPROVE Sarah's loan ✓
```

---

## Key Takeaways

### What Task 5 Does:
1. **Splits data** into training (80%) and testing (20%)
2. **Trains 4 models**: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting
3. **Tunes hyperparameters** to optimize performance
4. **Evaluates** using 5 metrics: Accuracy, Precision, Recall, F1, ROC-AUC
5. **Selects best model** (usually Random Forest or Gradient Boosting)
6. **Saves model** for deployment in Task 6

### Why Each Step Matters:
- **Split**: Prevents overfitting, ensures model works on new data
- **Multiple models**: Different algorithms have different strengths
- **Tuning**: Optimizes performance
- **Evaluation**: Measures how good the model really is
- **Save**: Makes model reusable without retraining

### Business Impact:
- **85-90% accuracy** = Correctly identify most risky customers
- **High precision** = Few false approvals (less money lost)
- **High recall** = Don't reject too many good customers (more sales)
- **Fast predictions** = Instant credit decisions

**Result: A production-ready model that can predict credit risk with 85-90% accuracy!**
