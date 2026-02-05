# Task 5: Modeling - Complete Guide with All WH Questions

## WHAT is Task 5?

**Task 5 is building and training machine learning models to predict if a customer will repay their loan.**

**Simple Analogy:** 
Teaching a computer to be a credit officer who can instantly decide: "Should we give this person a loan?"

**Input:** Customer features (spending, transactions, fraud history)
**Output:** Prediction (Good customer or Bad customer) + Confidence score

---

## WHY do we need Task 5?

### Business Problem:
- Bank receives 1000 loan applications per day
- Manual review takes 2-3 days per application
- Human reviewers are inconsistent and expensive

### Solution:
- Train a model once on historical data
- Model predicts in 0.5 seconds
- Consistent decisions 24/7
- 85-90% accuracy

**Without Task 5:** No automation, no scalability, no buy-now-pay-later service

---

## WHEN does Task 5 happen?

**In the project timeline:**
```
Task 1: Learn theory ✓
Task 2: Explore data ✓
Task 3: Engineer features ✓
Task 4: Create labels (Good/Bad) ✓
Task 5: BUILD MODELS ← We are here
Task 6: Deploy API (uses Task 5 model)
```

**Task 5 happens AFTER you have:**
- Clean features (from Task 3)
- Labels for training (from Task 4)

---

## WHERE is Task 5 used?

**In your project structure:**
```
notebooks/Task-5_Modelling.ipynb ← The actual work happens here
```

**In the real world:**
- Credit card approvals
- Loan applications
- Buy-now-pay-later services
- Insurance underwriting
- Any risk assessment decision

---

## WHO uses the results of Task 5?

1. **Task 6 (API):** Loads the trained model to make real-time predictions
2. **Bank managers:** Review model performance metrics
3. **Regulators:** Audit model for fairness and compliance
4. **Data scientists:** Monitor and retrain model periodically
5. **eCommerce platform:** Gets instant credit decisions for customers

---

## HOW does Task 5 work? (Complete Process)

### Overview of Steps:
```
1. Split Data (Train/Test)
2. Choose Models
3. Train Models
4. Tune Hyperparameters
5. Evaluate Performance
6. Select Best Model
7. Save Model
```

Let's go deep into each step...

---

## Step 1: Split Data - WHY and HOW?