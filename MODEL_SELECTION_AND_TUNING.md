# Model Selection, Training, and Hyperparameter Tuning

## The Complete Process Flow

```
Step 1: Model Selection → Choose algorithms to try
Step 2: Initial Training → Train with default settings  
Step 3: Evaluate → See which performs best
Step 4: Hyperparameter Tuning → Optimize top models
Step 5: Final Selection → Pick the winner
```

---

## Part 1: Model Selection - Choosing Algorithms

### WHAT is Model Selection?

**Choosing which machine learning algorithms to try on your data.**

### HOW It Works in Your Project

```python
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Select candidate models
models = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier()
}
```

### WHY These 4 Models?

**Based on your credit scoring problem:**
- Binary classification (Good/Bad)
- 10,000 customers
- 80% good, 20% bad (imbalanced)
- Need high accuracy

**Each model serves a purpose:**
- **Logistic Regression:** Fast baseline
- **Decision Tree:** Interpretable
- **Random Forest:** High accuracy
- **Gradient Boosting:** Highest accuracy

---

## Part 2: Initial Training - Testing with Defaults

### WHAT Happens?

**Train each model with default hyperparameters to see baseline performance.**

### Complete Code Example

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import pandas as pd

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train and evaluate each model
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    results[name] = {
        'Accuracy': accuracy,
        'ROC-AUC': roc_auc
    }
    
    print(f"  Accuracy: {accuracy:.3f}")
    print(f"  ROC-AUC: {roc_auc:.3f}")

# Compare results
results_df = pd.DataFrame(results).T.sort_values('ROC-AUC', ascending=False)
print("\n" + "="*50)
print("MODEL COMPARISON (Default Settings)")
print("="*50)
print(results_df)
```

### Typical Output

```
Training Logistic Regression...
  Accuracy: 0.820
  ROC-AUC: 0.870

Training Decision Tree...
  Accuracy: 0.790
  ROC-AUC: 0.820

Training Random Forest...
  Accuracy: 0.880
  ROC-AUC: 0.920

Training Gradient Boosting...
  Accuracy: 0.875
  ROC-AUC: 0.915

==================================================
MODEL COMPARISON (Default Settings)
==================================================
                      Accuracy  ROC-AUC
Random Forest           0.880    0.920  ← Best
Gradient Boosting       0.875    0.915  ← Second
Logistic Regression     0.820    0.870
Decision Tree           0.790    0.820
```

### Decision: Select Top 2 for Tuning

```python
# Select top 2 models
top_models = results_df.head(2).index.tolist()
print(f"\nSelected for hyperparameter tuning: {top_models}")
# Output: ['Random Forest', 'Gradient Boosting']
```

**WHY only top 2?**
- Tuning is time-consuming
- Lower models won't catch up
- Focus effort where it matters

---

## Part 3: WHAT Are Hyperparameters?

### Definition

**Settings you choose BEFORE training that control HOW the model learns.**

### Analogy: Baking a Cake

```
HYPERPARAMETERS (you set before baking):
├─ Oven temperature: 350°F
├─ Baking time: 30 minutes
└─ Pan size: 9 inches

PARAMETERS (learned during baking):
├─ How cake rises
├─ Texture
└─ Moisture

You control hyperparameters → They affect parameters
```

### Machine Learning Example

```
HYPERPARAMETERS (you set):
├─ n_estimators: 100 trees
├─ max_depth: 20 levels deep
└─ learning_rate: 0.1

PARAMETERS (model learns):
├─ Which features to split on
├─ Split thresholds
└─ Leaf predictions

You set hyperparameters → Model learns parameters during training
```

---

## Part 4: Key Hyperparameters Explained

### Random Forest Hyperparameters

#### 1. n_estimators (Number of Trees)

**WHAT:** How many decision trees to build

```
n_estimators=50:  85% accuracy, fast
n_estimators=100: 88% accuracy, medium
n_estimators=200: 88.5% accuracy, slow

Sweet spot: 100-150
```

**WHY it matters:** More trees = better, but diminishing returns

#### 2. max_depth (Tree Depth)

**WHAT:** How deep each tree can grow

```
max_depth=5:  Underfits (too simple)
max_depth=20: Just right
max_depth=50: Overfits (memorizes training data)
```

**Visual:**
```
Depth 5:
  Root
  ├─ Level 1
  │  ├─ Level 2
  │  │  ├─ Level 3
  │  │  │  ├─ Level 4
  │  │  │  │  └─ Level 5 (stop here)

Depth 20: Goes much deeper
```

#### 3. min_samples_split

**WHAT:** Minimum samples needed to split a node

```
min_samples_split=2:  Splits easily (overfits)
min_samples_split=10: More conservative
min_samples_split=50: Very conservative (underfits)
```

#### 4. min_samples_leaf

**WHAT:** Minimum samples in each leaf

```
min_samples_leaf=1:  Can have 1 sample leaves (overfits)
min_samples_leaf=5:  Requires 5 samples minimum
min_samples_leaf=20: Very conservative
```

### Gradient Boosting Hyperparameters

#### 1. n_estimators (Number of Rounds)

**WHAT:** How many trees to build sequentially

```
n_estimators=50:  May underfit
n_estimators=100: Good balance
n_estimators=500: May overfit (without early stopping)
```

#### 2. learning_rate

**WHAT:** How much each tree contributes

```
learning_rate=0.01: Slow learning, needs 1000 trees
learning_rate=0.1:  Balanced, needs 100 trees ✓
learning_rate=0.5:  Fast learning, overfits
```

**Formula:**
```
Prediction = Tree1 + (0.1 × Tree2) + (0.1 × Tree3) + ...
                      ↑
                learning_rate
```

#### 3. max_depth

**WHAT:** Depth of each tree

```
max_depth=3: Shallow trees (GBM standard) ✓
max_depth=5: Medium depth
max_depth=10: Too deep for GBM
```

**Note:** GBM uses shallow trees (3-5), unlike Random Forest (15-25)

#### 4. subsample

**WHAT:** Fraction of data to use per tree

```
subsample=1.0: Use all data (may overfit)
subsample=0.8: Use 80% (better generalization) ✓
subsample=0.5: Use 50% (too much randomness)
```

---

## Part 5: HOW Hyperparameter Tuning Works

### Method 1: Grid Search (Exhaustive)

**Concept:** Try every possible combination

#### Step-by-Step Process

```python
from sklearn.model_selection import GridSearchCV

# Step 1: Define parameter grid
param_grid = {
    'n_estimators': [50, 100, 150],      # 3 options
    'max_depth': [10, 20, 30],           # 3 options
    'min_samples_split': [5, 10, 20]     # 3 options
}
# Total: 3 × 3 × 3 = 27 combinations

# Step 2: Create grid search
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,                    # 5-fold cross-validation
    scoring='roc_auc',       # Optimize for ROC-AUC
    n_jobs=-1,               # Use all CPU cores
    verbose=2                # Show progress
)

# Step 3: Run search (trains 27 × 5 = 135 models!)
print("Starting Grid Search...")
grid_search.fit(X_train, y_train)

# Step 4: Get results
print(f"\nBest parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.3f}")

# Step 5: Get best model
best_model = grid_search.best_estimator_
```

#### What Happens Behind the Scenes

```
Combination 1: n_estimators=50, max_depth=10, min_samples_split=5
  Fold 1: Train on 640, test on 160 → 0.850
  Fold 2: Train on 640, test on 160 → 0.870
  Fold 3: Train on 640, test on 160 → 0.860
  Fold 4: Train on 640, test on 160 → 0.855
  Fold 5: Train on 640, test on 160 → 0.865
  Average: 0.860

Combination 2: n_estimators=50, max_depth=10, min_samples_split=10
  Fold 1-5: ... → Average: 0.865

... Continue for all 27 combinations ...

Combination 14: n_estimators=100, max_depth=20, min_samples_split=10
  Fold 1-5: ... → Average: 0.920 ← Best!

... Continue remaining ...

Final: Select Combination 14 as best
```

### Method 2: Random Search (Sampling)

**Concept:** Randomly try combinations

```python
from sklearn.model_selection import RandomizedSearchCV

# Define parameter distributions
param_distributions = {
    'n_estimators': [50, 100, 150, 200],
    'max_depth': [10, 15, 20, 25, 30],
    'min_samples_split': [5, 10, 15, 20],
    'min_samples_leaf': [2, 5, 10]
}

# Random search
random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=param_distributions,
    n_iter=20,              # Try 20 random combinations
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train)

print(f"Best parameters: {random_search.best_params_}")
print(f"Best score: {random_search.best_score_:.3f}")
```

#### Comparison

```
Grid Search:
├─ Tries: ALL combinations (27)
├─ Time: 2 hours
├─ Models trained: 27 × 5 = 135
└─ Finds: Guaranteed best in grid

Random Search:
├─ Tries: RANDOM combinations (20)
├─ Time: 1.5 hours
├─ Models trained: 20 × 5 = 100
└─ Finds: Often good enough
```

---

## Part 6: Cross-Validation Explained

### WHAT is Cross-Validation?

**Testing model on multiple splits to get reliable performance estimate.**

### WHY Needed?

**Problem:**
```
Test set: 200 customers
What if these 200 are not representative?
Result might be lucky or unlucky!
```

**Solution: 5-Fold Cross-Validation**

```
Training Data (800 customers) → Split into 5 equal parts

┌─────────────────────────────────────────┐
│ Fold 1 │ Fold 2 │ Fold 3 │ Fold 4 │ Fold 5 │
│  160   │  160   │  160   │  160   │  160   │
└─────────────────────────────────────────┘

Round 1: Train on [2,3,4,5], Test on [1] → 88.5%
Round 2: Train on [1,3,4,5], Test on [2] → 90.2%
Round 3: Train on [1,2,4,5], Test on [3] → 87.8%
Round 4: Train on [1,2,3,5], Test on [4] → 89.1%
Round 5: Train on [1,2,3,4], Test on [5] → 91.0%

Average: 89.3% ← More reliable!
Standard Deviation: 1.2% ← Shows consistency
```

### Connection to Hyperparameter Tuning

```
For EACH hyperparameter combination:
  Do 5-fold cross-validation
  Get average score
  
Example:
Combination: n_estimators=100, max_depth=20
  → 5-fold CV → Average: 89.3%
  
Combination: n_estimators=150, max_depth=25
  → 5-fold CV → Average: 91.2% ← Better!
```

---

## Part 7: Complete Workflow Example

```python
# ============================================
# STEP 1: PREPARE DATA
# ============================================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training: {len(X_train)} samples")
print(f"Testing: {len(X_test)} samples")

# ============================================
# STEP 2: MODEL SELECTION (Quick Test)
# ============================================
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}

print("\n" + "="*50)
print("INITIAL MODEL COMPARISON")
print("="*50)

for name, model in models.items():
    model.fit(X_train, y_train)
    score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{name}: {score:.3f}")

# Output:
# Random Forest: 0.920
# Gradient Boosting: 0.915

# ============================================
# STEP 3: TUNE RANDOM FOREST
# ============================================
from sklearn.model_selection import GridSearchCV

print("\n" + "="*50)
print("TUNING RANDOM FOREST")
print("="*50)

rf_param_grid = {
    'n_estimators': [100, 150, 200],
    'max_depth': [15, 20, 25],
    'min_samples_split': [5, 10, 15],
    'min_samples_leaf': [2, 5, 10]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(X_train, y_train)

print(f"\nBest parameters: {rf_grid.best_params_}")
print(f"Best CV score: {rf_grid.best_score_:.3f}")

# ============================================
# STEP 4: TUNE GRADIENT BOOSTING
# ============================================
print("\n" + "="*50)
print("TUNING GRADIENT BOOSTING")
print("="*50)

gbm_param_grid = {
    'n_estimators': [100, 150, 200],
    'learning_rate': [0.05, 0.1, 0.15],
    'max_depth': [3, 5, 7],
    'subsample': [0.8, 0.9, 1.0]
}

gbm_grid = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    gbm_param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

gbm_grid.fit(X_train, y_train)

print(f"\nBest parameters: {gbm_grid.best_params_}")
print(f"Best CV score: {gbm_grid.best_score_:.3f}")

# ============================================
# STEP 5: FINAL EVALUATION
# ============================================
print("\n" + "="*50)
print("FINAL TEST SET EVALUATION")
print("="*50)

best_rf = rf_grid.best_estimator_
best_gbm = gbm_grid.best_estimator_

rf_test_score = roc_auc_score(y_test, best_rf.predict_proba(X_test)[:, 1])
gbm_test_score = roc_auc_score(y_test, best_gbm.predict_proba(X_test)[:, 1])

print(f"Random Forest (tuned): {rf_test_score:.3f}")
print(f"Gradient Boosting (tuned): {gbm_test_score:.3f}")

# ============================================
# STEP 6: SELECT WINNER
# ============================================
if gbm_test_score > rf_test_score:
    final_model = best_gbm
    winner = "Gradient Boosting"
else:
    final_model = best_rf
    winner = "Random Forest"

print(f"\nWINNER: {winner}")
print(f"Final Score: {max(rf_test_score, gbm_test_score):.3f}")

# ============================================
# STEP 7: SAVE MODEL
# ============================================
import pickle

with open('credit_scoring_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)

print("\nModel saved successfully!")
```

---

## Part 8: The Connection Between Everything

### Visual Flow

```
┌─────────────────────────────────────┐
│      MODEL SELECTION                │
│  Choose: RF, GBM, LR, DT            │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│   INITIAL TRAINING (Defaults)       │
│  Train each with default settings   │
│  RF: 0.920, GBM: 0.915             │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│   SELECT TOP MODELS                 │
│  Choose: RF and GBM                 │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│   HYPERPARAMETER TUNING             │
│  For each combination:              │
│    → Train model                    │
│    → 5-fold cross-validation        │
│    → Get average score              │
│  Select best combination            │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│   FINAL EVALUATION                  │
│  Test tuned models on test set      │
│  RF: 0.935, GBM: 0.942             │
└──────────────┬──────────────────────┘
               ↓
┌─────────────────────────────────────┐
│   SELECT WINNER                     │
│  GBM wins! Save for deployment      │
└─────────────────────────────────────┘
```

### Key Insights

**1. Training happens multiple times:**
```
Initial training: 4 models × 1 time = 4 trainings
Hyperparameter tuning: 27 combinations × 5 folds × 2 models = 270 trainings
Total: 274 model trainings!
```

**2. Hyperparameters control training:**
```
Different hyperparameters → Different training behavior → Different results
```

**3. Cross-validation ensures reliability:**
```
Single test: Might be lucky (90%)
5-fold CV: More reliable (89.3% ± 1.2%)
```

**4. Tuning improves performance:**
```
Default RF: 0.920
Tuned RF: 0.935
Improvement: +1.5% = Thousands saved!
```

---

## Summary

**Model Selection:** Choose which algorithms to try
**Training:** Model learns patterns from data
**Hyperparameters:** Settings that control how training happens
**Tuning:** Find best hyperparameter combination
**Cross-Validation:** Reliable performance estimate
**Connection:** Tuning requires many trainings with different hyperparameters

**Result:** Optimized model ready for deployment!
