# Complete Credit Scoring Workflow: Task 1 to Task 6

## Overview: The Complete Journey

```
Task 1: Understanding Credit Risk (Theory)
   ↓
Task 2: Exploratory Data Analysis (Understand Data)
   ↓
Task 3: Feature Engineering (Prepare Data)
   ↓
Task 4: Default Estimator & WoE Binning (Create Labels)
   ↓
Task 5: Modeling (Build Prediction System) ← MAIN FOCUS
   ↓
Task 6: Model Serving API (Deploy to Production)
```

---

## Task 1: Understanding Credit Risk

### What You Do
Research and understand credit risk concepts, Basel II requirements, and industry standards.

### Output
- Clear definition of "default"
- Understanding of good vs bad customers
- Knowledge of regulatory requirements

### Time: 1-2 days

---

## Task 2: Exploratory Data Analysis

### What You Do
Analyze transaction data to understand patterns, quality, and relationships.

### Key Steps
1. Load data
2. Check data types and structure
3. Calculate summary statistics
4. Visualize distributions
5. Identify missing values
6. Detect outliers
7. Analyze fraud patterns by channel

### Output
- Data quality report
- Feature distributions
- Correlation matrix
- Fraud analysis insights

### Time: 2-3 days

---

## Task 3: Feature Engineering

### What You Do
Transform raw transactions into predictive customer-level features.

### Key Steps
1. Aggregate features per customer
2. Extract time-based features
3. Encode categorical variables
4. Handle missing values
5. Normalize/standardize features
6. Calculate WoE transformations

### Output
- Clean dataset with engineered features
- Customer-level data ready for modeling

### Time: 3-4 days

---

## Task 4: Default Estimator & WoE Binning

### What You Do
Create target variable (Good/Bad labels) using RFMS framework.

### Key Steps
1. Calculate RFMS scores
2. Set threshold for Good/Bad classification
3. Apply WoE binning to features

### Output
- Binary labels for each customer (0=Good, 1=Bad)
- WoE-transformed features

### Time: 2-3 days

---

## Task 5: Modeling (DETAILED WORKFLOW)

### Overview
Build and optimize machine learning models to predict customer creditworthiness.

### Time: 5-7 days

---

### PHASE 1: Data Preparation (Day 1)

#### Step 1.1: Load Prepared Data
```python
import pandas as pd
import numpy as np

# Load data from Task 3 and Task 4
df = pd.read_csv('customer_features.csv')

# Separate features and target
X = df.drop(['CustomerId', 'GoodBad'], axis=1)
y = df['GoodBad']  # 0=Good, 1=Bad

print(f"Features shape: {X.shape}")
print(f"Target distribution:\n{y.value_counts()}")
```

#### Step 1.2: Train-Test Split
```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% for testing
    random_state=42,    # Reproducibility
    stratify=y          # Keep same ratio of Good/Bad
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
```

**Output:**
```
Training set: 8000 samples
Test set: 2000 samples
```

---

### PHASE 2: Model Selection (Day 1-2)

#### Step 2.1: Import Models
```python
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.metrics import f1_score, roc_auc_score, classification_report
```

#### Step 2.2: Define Candidate Models
```python
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42)
}
```

#### Step 2.3: Train and Evaluate All Models
```python
results = {}

for name, model in models.items():
    print(f"\n{'='*60}")
    print(f"Training {name}...")
    print('='*60)
    
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    results[name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1 Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_prob)
    }
    
    # Print results
    for metric, value in results[name].items():
        print(f"{metric}: {value:.3f}")
```

#### Step 2.4: Compare Results
```python
import pandas as pd

results_df = pd.DataFrame(results).T
results_df = results_df.sort_values('ROC-AUC', ascending=False)

print("\n" + "="*60)
print("MODEL COMPARISON (Default Settings)")
print("="*60)
print(results_df)
```

**Typical Output:**
```
                      Accuracy  Precision  Recall  F1 Score  ROC-AUC
Random Forest           0.880      0.860   0.840     0.850    0.920
Gradient Boosting       0.875      0.855   0.835     0.845    0.915
Logistic Regression     0.820      0.800   0.780     0.790    0.870
Decision Tree           0.790      0.770   0.750     0.760    0.820
```

#### Step 2.5: Select Top Models
```python
# Select top 2 models for hyperparameter tuning
top_models = results_df.head(2).index.tolist()
print(f"\nSelected for tuning: {top_models}")
```

**Output:** `['Random Forest', 'Gradient Boosting']`

---

### PHASE 3: Hyperparameter Tuning - Random Forest (Day 3-4)

#### Step 3.1: Define Parameter Grid
```python
from sklearn.model_selection import GridSearchCV

rf_param_grid = {
    'n_estimators': [100, 150, 200],
    'max_depth': [15, 20, 25, 30],
    'min_samples_split': [5, 10, 15],
    'min_samples_leaf': [2, 5, 10],
    'max_features': ['sqrt', 'log2']
}

print(f"Total combinations: {3*4*3*3*2} = 216")
```

#### Step 3.2: Create Grid Search
```python
rf_grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=rf_param_grid,
    cv=5,                    # 5-fold cross-validation
    scoring='roc_auc',       # Optimize for ROC-AUC
    n_jobs=-1,               # Use all CPU cores
    verbose=2                # Show progress
)
```

#### Step 3.3: Run Grid Search
```python
print("\n" + "="*60)
print("TUNING RANDOM FOREST")
print("="*60)
print("This will train 216 × 5 = 1080 models...")
print("Estimated time: 30-60 minutes\n")

rf_grid.fit(X_train, y_train)
```

#### Step 3.4: Get Best Parameters
```python
print("\n" + "="*60)
print("RANDOM FOREST TUNING RESULTS")
print("="*60)
print(f"Best parameters: {rf_grid.best_params_}")
print(f"Best CV score: {rf_grid.best_score_:.3f}")

# Get best model
best_rf = rf_grid.best_estimator_
```

**Typical Output:**
```
Best parameters: {
    'n_estimators': 150,
    'max_depth': 20,
    'min_samples_split': 10,
    'min_samples_leaf': 5,
    'max_features': 'sqrt'
}
Best CV score: 0.935
```

---

### PHASE 4: Hyperparameter Tuning - Gradient Boosting (Day 4-5)

#### Step 4.1: Define Parameter Grid
```python
gbm_param_grid = {
    'n_estimators': [100, 150, 200],
    'learning_rate': [0.05, 0.1, 0.15],
    'max_depth': [3, 5, 7],
    'min_samples_split': [10, 20, 30],
    'subsample': [0.8, 0.9, 1.0]
}

print(f"Total combinations: {3*3*3*3*3} = 243")
```

#### Step 4.2: Create Grid Search
```python
gbm_grid = GridSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
    param_grid=gbm_param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=2
)
```

#### Step 4.3: Run Grid Search
```python
print("\n" + "="*60)
print("TUNING GRADIENT BOOSTING")
print("="*60)
print("This will train 243 × 5 = 1215 models...")
print("Estimated time: 45-90 minutes\n")

gbm_grid.fit(X_train, y_train)
```

#### Step 4.4: Get Best Parameters
```python
print("\n" + "="*60)
print("GRADIENT BOOSTING TUNING RESULTS")
print("="*60)
print(f"Best parameters: {gbm_grid.best_params_}")
print(f"Best CV score: {gbm_grid.best_score_:.3f}")

# Get best model
best_gbm = gbm_grid.best_estimator_
```

**Typical Output:**
```
Best parameters: {
    'n_estimators': 150,
    'learning_rate': 0.1,
    'max_depth': 5,
    'min_samples_split': 20,
    'subsample': 0.9
}
Best CV score: 0.942
```

---

### PHASE 5: Final Evaluation (Day 5-6)

#### Step 5.1: Evaluate on Test Set
```python
print("\n" + "="*60)
print("FINAL TEST SET EVALUATION")
print("="*60)

# Random Forest
rf_pred = best_rf.predict(X_test)
rf_prob = best_rf.predict_proba(X_test)[:, 1]

rf_metrics = {
    'Accuracy': accuracy_score(y_test, rf_pred),
    'Precision': precision_score(y_test, rf_pred),
    'Recall': recall_score(y_test, rf_pred),
    'F1 Score': f1_score(y_test, rf_pred),
    'ROC-AUC': roc_auc_score(y_test, rf_prob)
}

print("\nRandom Forest (Tuned):")
for metric, value in rf_metrics.items():
    print(f"  {metric}: {value:.3f}")

# Gradient Boosting
gbm_pred = best_gbm.predict(X_test)
gbm_prob = best_gbm.predict_proba(X_test)[:, 1]

gbm_metrics = {
    'Accuracy': accuracy_score(y_test, gbm_pred),
    'Precision': precision_score(y_test, gbm_pred),
    'Recall': recall_score(y_test, gbm_pred),
    'F1 Score': f1_score(y_test, gbm_pred),
    'ROC-AUC': roc_auc_score(y_test, gbm_prob)
}

print("\nGradient Boosting (Tuned):")
for metric, value in gbm_metrics.items():
    print(f"  {metric}: {value:.3f}")
```

#### Step 5.2: Detailed Classification Report
```python
print("\n" + "="*60)
print("DETAILED CLASSIFICATION REPORT")
print("="*60)

print("\nRandom Forest:")
print(classification_report(y_test, rf_pred, target_names=['Good', 'Bad']))

print("\nGradient Boosting:")
print(classification_report(y_test, gbm_pred, target_names=['Good', 'Bad']))
```

#### Step 5.3: Confusion Matrix
```python
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Random Forest
cm_rf = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Random Forest')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# Gradient Boosting
cm_gbm = confusion_matrix(y_test, gbm_pred)
sns.heatmap(cm_gbm, annot=True, fmt='d', cmap='Greens', ax=axes[1])
axes[1].set_title('Gradient Boosting')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('confusion_matrices.png')
plt.show()
```

#### Step 5.4: Feature Importance
```python
# Get feature importance
rf_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_rf.feature_importances_
}).sort_values('Importance', ascending=False)

gbm_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_gbm.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n" + "="*60)
print("TOP 10 IMPORTANT FEATURES")
print("="*60)

print("\nRandom Forest:")
print(rf_importance.head(10))

print("\nGradient Boosting:")
print(gbm_importance.head(10))
```

---

### PHASE 6: Model Selection and Saving (Day 6-7)

#### Step 6.1: Select Winner
```python
print("\n" + "="*60)
print("FINAL MODEL SELECTION")
print("="*60)

if gbm_metrics['ROC-AUC'] > rf_metrics['ROC-AUC']:
    final_model = best_gbm
    winner = "Gradient Boosting"
    final_score = gbm_metrics['ROC-AUC']
else:
    final_model = best_rf
    winner = "Random Forest"
    final_score = rf_metrics['ROC-AUC']

print(f"\nWINNER: {winner}")
print(f"Final ROC-AUC Score: {final_score:.3f}")
```

#### Step 6.2: Save Model
```python
import pickle
import joblib

# Save using pickle
with open('models/credit_scoring_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)

# Also save using joblib (alternative, often better for sklearn)
joblib.dump(final_model, 'models/credit_scoring_model.joblib')

print("\nModel saved successfully!")
print("  - models/credit_scoring_model.pkl")
print("  - models/credit_scoring_model.joblib")
```

#### Step 6.3: Save Scaler (if used)
```python
# If you used StandardScaler in Task 3
from sklearn.preprocessing import StandardScaler

# Save scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Scaler saved: models/scaler.pkl")
```

#### Step 6.4: Save Model Metadata
```python
import json
from datetime import datetime

metadata = {
    'model_type': winner,
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'training_samples': len(X_train),
    'test_samples': len(X_test),
    'features': list(X.columns),
    'best_parameters': best_gbm.get_params() if winner == "Gradient Boosting" else best_rf.get_params(),
    'performance_metrics': gbm_metrics if winner == "Gradient Boosting" else rf_metrics
}

with open('models/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=4)

print("Metadata saved: models/model_metadata.json")
```

#### Step 6.5: Create Model Card
```python
model_card = f"""
# Credit Scoring Model Card

## Model Information
- **Model Type:** {winner}
- **Training Date:** {metadata['training_date']}
- **Training Samples:** {metadata['training_samples']}
- **Test Samples:** {metadata['test_samples']}

## Performance Metrics
- **Accuracy:** {final_score:.3f}
- **Precision:** {gbm_metrics['Precision'] if winner == "Gradient Boosting" else rf_metrics['Precision']:.3f}
- **Recall:** {gbm_metrics['Recall'] if winner == "Gradient Boosting" else rf_metrics['Recall']:.3f}
- **F1 Score:** {gbm_metrics['F1 Score'] if winner == "Gradient Boosting" else rf_metrics['F1 Score']:.3f}
- **ROC-AUC:** {final_score:.3f}

## Best Hyperparameters
{json.dumps(metadata['best_parameters'], indent=2)}

## Top 5 Important Features
{rf_importance.head(5) if winner == "Random Forest" else gbm_importance.head(5)}

## Usage
```python
import pickle

# Load model
with open('models/credit_scoring_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Make prediction
prediction = model.predict(new_customer_features)
probability = model.predict_proba(new_customer_features)
```
"""

with open('models/MODEL_CARD.md', 'w') as f:
    f.write(model_card)

print("Model card created: models/MODEL_CARD.md")
```

---

## Task 6: Model Serving API

### What You Do
Deploy the trained model as a REST API for real-time predictions.

### Key Steps

#### Step 6.1: Create Flask API
```python
from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model
with open('models/credit_scoring_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load scaler
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from request
    data = request.get_json()
    
    # Convert to array
    features = np.array(data['features']).reshape(1, -1)
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Predict
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]
    
    # Return result
    return jsonify({
        'prediction': 'Good' if prediction == 0 else 'Bad',
        'probability_good': float(probability[0]),
        'probability_bad': float(probability[1]),
        'risk_score': float(probability[1] * 100)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

#### Step 6.2: Test API
```python
import requests

# Test data
test_customer = {
    'features': [450, 10, 0, 5, 45, ...]  # Customer features
}

# Make request
response = requests.post('http://localhost:5000/predict', json=test_customer)

# Print result
print(response.json())
```

**Output:**
```json
{
    "prediction": "Good",
    "probability_good": 0.87,
    "probability_bad": 0.13,
    "risk_score": 13.0
}
```

### Time: 2-3 days

---

## Complete Timeline Summary

```
Task 1: Understanding Credit Risk        → 1-2 days
Task 2: Exploratory Data Analysis        → 2-3 days
Task 3: Feature Engineering              → 3-4 days
Task 4: Default Estimator & WoE Binning  → 2-3 days
Task 5: Modeling (MAIN FOCUS)            → 5-7 days
  ├─ Data Preparation                    → 0.5 day
  ├─ Model Selection                     → 1 day
  ├─ Hyperparameter Tuning (RF)          → 1.5 days
  ├─ Hyperparameter Tuning (GBM)         → 1.5 days
  ├─ Final Evaluation                    → 1 day
  └─ Model Saving & Documentation        → 0.5 day
Task 6: Model Serving API                → 2-3 days

TOTAL: 15-22 days (3-4 weeks)
```

---

## Key Deliverables

### From Task 5:
1. Trained and optimized model (.pkl file)
2. Model performance report
3. Feature importance analysis
4. Confusion matrices
5. Model metadata and documentation
6. Model card

### Ready for Task 6:
- Saved model file
- Scaler file
- Feature list
- Performance metrics
- Ready for API deployment

---

## Success Criteria

✓ **Model Performance:**
- ROC-AUC > 0.90
- Precision > 0.85
- Recall > 0.85

✓ **Model Robustness:**
- Cross-validation score stable (std < 0.02)
- Test performance close to CV performance

✓ **Business Value:**
- Catches >85% of bad customers
- Approves >85% of good customers
- Saves thousands in prevented defaults

**Result: Production-ready credit scoring model!**
