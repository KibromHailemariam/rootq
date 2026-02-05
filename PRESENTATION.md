# Credit Scoring Model - Project Presentation

## Project Overview

### What is This Project?
A complete credit scoring system for Bati Bank to enable buy-now-pay-later services in partnership with an eCommerce platform. The system evaluates customer creditworthiness and assigns risk scores to determine loan eligibility.

### Business Problem
- **Challenge**: Enable customers to buy products on credit while minimizing default risk
- **Solution**: Build a data-driven credit scoring model that predicts which customers are likely to repay loans
- **Impact**: Reduce financial losses, increase customer satisfaction, and comply with Basel II Capital Accord

---

## Task 1: Understanding Credit Risk

### What We Did
- Researched credit risk fundamentals and industry standards
- Studied Basel II Capital Accord requirements
- Reviewed academic and industry best practices for credit scoring

### Why This Matters
**Foundation for Everything**: Before building any model, we need to understand:
- What is "default" in financial terms?
- What factors contribute to credit risk?
- How do banks traditionally assess creditworthiness?
- What regulatory requirements must we meet?

### Key Concepts Established
1. **Default Definition**: When a borrower fails to repay loan principal and interest within the specified timeframe
2. **Credit Risk**: The probability that a borrower will default on their obligations
3. **Risk Categories**: Classifying customers as "good" (low risk) or "bad" (high risk)

### Connection to Next Tasks
This theoretical foundation guides our entire approach:
- Helps us identify which features to analyze (Task 2)
- Informs how we engineer new features (Task 3)
- Defines our target variable for modeling (Task 4)

---

## Task 2: Exploratory Data Analysis (EDA)

### What We Did

#### 1. **Data Overview & Structure**
- Examined dataset dimensions (rows, columns)
- Identified data types for each feature
- Understood the transaction-level nature of the data

**Why Important**: Know what data we have before we can use it. Understanding structure prevents errors and guides preprocessing decisions.

#### 2. **Basic Statistics for Amount**
- Calculated mean, median, standard deviation
- Identified min/max transaction values
- Analyzed quartiles and percentiles

**Why Important**: 
- Reveals typical transaction patterns
- Identifies unusual values that might indicate fraud or data errors
- Helps set thresholds for risk assessment
- **Business Value**: Large transactions might carry higher risk

#### 3. **Visualize Amount Distribution**
- Created histograms and density plots
- Examined skewness and outliers

**Why Important**:
- Most transactions are small, but outliers exist
- Skewed distributions require special handling in models
- Helps identify if we need data transformation (log scaling, normalization)
- **Connection to Credit Risk**: Unusual spending patterns can indicate risk

#### 4. **Subset Relevant Data**
- Filtered data by specific criteria
- Focused on meaningful transaction types
- Removed irrelevant or corrupted records

**Why Important**:
- Improves model quality by removing noise
- Reduces computational costs
- Focuses analysis on credit-relevant transactions
- **Business Impact**: Better predictions with cleaner data

#### 5. **Fraudulent vs Non-Fraudulent Transactions by Channel (Bar Chart)**
- Compared fraud rates across web, Android, iOS, and other channels
- Visualized absolute counts and proportions

**Why Important**:
- **Risk Indicator**: Certain channels may have higher fraud rates
- **Feature Importance**: Channel becomes a predictive feature
- **Business Strategy**: Bank can implement channel-specific security measures
- **Connection to Credit Risk**: Fraud history correlates with default risk

#### 6. **Fraud Percentage by Channel**
- Calculated fraud rate as percentage for each channel
- Identified high-risk channels

**Why Important**:
- **Quantifies Risk**: Exact percentages help prioritize security efforts
- **Model Input**: Fraud rate becomes a feature for credit scoring
- **Business Decision**: May restrict credit for high-fraud channels
- **Regulatory Compliance**: Basel II requires fraud risk assessment

#### 7. **Interactive Visualizations**
- Created dynamic plots (Plotly, Bokeh)
- Enabled filtering and drill-down capabilities

**Why Important**:
- **Stakeholder Communication**: Non-technical executives can explore data
- **Pattern Discovery**: Interactive exploration reveals hidden insights
- **Presentation Tool**: Demonstrates findings to bank management
- **Decision Support**: Real-time data exploration for business questions

#### 8. **Custom Functions for Analysis**
- Built reusable functions for repetitive tasks
- Standardized analysis approach
- Created modular, maintainable code

**Why Important**:
- **Efficiency**: Analyze multiple features consistently
- **Reproducibility**: Same analysis can be repeated on new data
- **Scalability**: Easy to extend to new features or datasets
- **Quality Control**: Standardized approach reduces errors
- **Team Collaboration**: Other analysts can use the same functions

### Key Insights from EDA
- Identified which features correlate with fraud/default
- Discovered data quality issues requiring cleaning
- Found patterns in customer behavior across channels
- Established baseline statistics for comparison

### Connection to Task 3
EDA findings directly inform feature engineering:
- Missing values identified → imputation strategies
- Skewed distributions → transformation needs
- Categorical patterns → encoding approaches
- Correlations discovered → feature selection priorities

---

## Task 3: Feature Engineering

### What We Did

#### 1. **Aggregate Features**
Created customer-level summaries from transaction data:
- Total transaction amount per customer
- Average transaction amount
- Transaction count
- Standard deviation of amounts

**Why Important**:
- **Behavioral Patterns**: Spending habits indicate creditworthiness
- **Risk Signals**: High variability might indicate instability
- **Model Performance**: Aggregate features often have stronger predictive power than individual transactions

#### 2. **Extract Time-Based Features**
- Transaction hour, day, month, year
- Day of week, weekend vs weekday

**Why Important**:
- **Temporal Patterns**: Unusual transaction times may indicate fraud
- **Seasonality**: Spending patterns vary by time period
- **Credit Risk**: Consistent transaction timing suggests stability

#### 3. **Encode Categorical Variables**
- One-hot encoding for nominal categories (ProductCategory, ChannelId)
- Label encoding for ordinal categories

**Why Important**:
- **Model Compatibility**: Machine learning models require numerical inputs
- **Preserve Information**: Encoding maintains categorical relationships
- **Avoid Bias**: Proper encoding prevents false ordinal relationships

#### 4. **Handle Missing Values**
- Imputation strategies (mean, median, mode, KNN)
- Strategic removal when appropriate

**Why Important**:
- **Data Completeness**: Models can't handle missing values
- **Preserve Sample Size**: Imputation retains more data than deletion
- **Avoid Bias**: Missing data patterns might correlate with risk

#### 5. **Normalize/Standardize Features**
- Scaled numerical features to similar ranges
- Applied standardization (mean=0, std=1)

**Why Important**:
- **Model Performance**: Many algorithms perform better with scaled data
- **Fair Comparison**: Prevents features with large values from dominating
- **Convergence Speed**: Faster training for gradient-based models

#### 6. **Weight of Evidence (WoE) and Information Value (IV)**
- Calculated WoE for each feature bin
- Computed IV to measure predictive power
- Transformed features using WoE values

**Why Important**:
- **Credit Scoring Standard**: Industry-standard technique in banking
- **Interpretability**: WoE shows how each feature affects risk
- **Feature Selection**: IV identifies most predictive features
- **Monotonic Relationship**: Ensures logical relationship with default risk

### Connection to Task 4
Engineered features become inputs for:
- RFMS score calculation
- Default probability estimation
- WoE binning process

---

## Task 4: Default Estimator & WoE Binning

### What We Did

#### 1. **RFMS Framework**
Created a proxy for default risk using:
- **Recency**: How recently did the customer transact?
- **Frequency**: How often do they transact?
- **Monetary**: How much do they spend?
- **Stability**: How consistent is their behavior?

**Why Important**:
- **No Historical Default Data**: eCommerce platform is new, no loan history exists
- **Proxy Variable**: RFMS score estimates creditworthiness
- **Proven Framework**: Adapted from RFM marketing analysis
- **Business Logic**: Recent, frequent, high-value customers are lower risk

#### 2. **Good vs Bad Classification**
- Established RFMS threshold to separate customers
- High RFMS = "Good" (low risk)
- Low RFMS = "Bad" (high risk)

**Why Important**:
- **Target Variable**: Creates the label our model will predict
- **Binary Classification**: Simplifies the credit decision (approve/deny)
- **Interpretable**: Clear business meaning for stakeholders

#### 3. **Weight of Evidence (WoE) Binning**
- Grouped continuous variables into bins
- Calculated WoE for each bin
- Transformed features using WoE values

**Why Important**:
- **Handles Non-Linearity**: Captures complex relationships
- **Reduces Overfitting**: Binning smooths noise in data
- **Interpretability**: Each bin has clear business meaning
- **Industry Standard**: Required for regulatory compliance (Basel II)

### Connection to Task 5
- Good/Bad labels become the target variable for modeling
- WoE-transformed features improve model performance
- Binning strategy informs model interpretation

---

## Task 5: Modeling

### What We Did

#### 1. **Train-Test Split**
- Divided data into training (80%) and testing (20%) sets

**Why Important**:
- **Unbiased Evaluation**: Test on unseen data
- **Prevent Overfitting**: Ensures model generalizes
- **Realistic Performance**: Simulates real-world deployment

#### 2. **Model Selection**
Trained multiple algorithms:
- Logistic Regression (baseline, interpretable)
- Decision Trees (non-linear, visual)
- Random Forest (ensemble, robust)
- Gradient Boosting Machines (high performance)

**Why Important**:
- **No Single Best Model**: Different algorithms have different strengths
- **Comparison**: Identify which approach works best for our data
- **Ensemble Options**: Can combine models for better performance
- **Regulatory Approval**: Some banks prefer interpretable models (Logistic Regression)

#### 3. **Hyperparameter Tuning**
- Grid Search or Random Search
- Cross-validation for robust evaluation

**Why Important**:
- **Optimize Performance**: Find best model configuration
- **Avoid Overfitting**: Cross-validation ensures generalization
- **Maximize Business Value**: Better predictions = fewer defaults

#### 4. **Model Evaluation**
Metrics used:
- **Accuracy**: Overall correctness
- **Precision**: Of predicted "bad" customers, how many actually default?
- **Recall**: Of actual "bad" customers, how many did we catch?
- **F1 Score**: Balance between precision and recall
- **ROC-AUC**: Overall discrimination ability

**Why Important**:
- **Business Trade-offs**: 
  - High Precision: Fewer false alarms, but miss some risky customers
  - High Recall: Catch more risky customers, but reject some good ones
- **Cost Considerations**: False negatives (missed defaults) are expensive
- **Regulatory Requirements**: Must demonstrate model effectiveness

### Model Output
- Risk probability for each customer (0-1 scale)
- Credit score (converted from probability)
- Recommended loan amount and duration

### Connection to Task 6
Best-performing model is saved and deployed via API for real-time predictions.

---

## Task 6: Model Serving API

### What We Did

#### 1. **REST API Development**
- Built API using Flask/FastAPI
- Created endpoints for predictions
- Implemented request/response handling

**Why Important**:
- **Real-Time Decisions**: Instant credit approval at checkout
- **Integration**: eCommerce platform can call our API
- **Scalability**: Handle thousands of requests per day
- **Automation**: No manual credit assessment needed

#### 2. **API Endpoints**
- `/predict`: Returns risk score for a customer
- `/credit_decision`: Recommends approve/deny with loan terms

**Why Important**:
- **Business Process**: Seamlessly integrates into purchase flow
- **Customer Experience**: Fast approval improves satisfaction
- **Operational Efficiency**: Reduces manual work for bank staff

#### 3. **Deployment**
- Hosted on cloud platform or web server
- Monitored for performance and errors

**Why Important**:
- **Production Ready**: Moves from research to business value
- **Reliability**: Ensures system is always available
- **Monitoring**: Detect and fix issues quickly

---

## Project Flow: How Everything Connects

```
Task 1 (Theory) → Defines what we're solving
         ↓
Task 2 (EDA) → Understand the data we have
         ↓
Task 3 (Feature Engineering) → Create predictive features
         ↓
Task 4 (Default Proxy) → Define target variable
         ↓
Task 5 (Modeling) → Build prediction system
         ↓
Task 6 (API) → Deploy for business use
```

### The Complete Story

1. **Started with Theory**: Understood credit risk and regulatory requirements
2. **Explored Data**: Discovered patterns, quality issues, and relationships
3. **Engineered Features**: Transformed raw transactions into predictive signals
4. **Created Target**: Defined "good" vs "bad" customers using RFMS
5. **Built Models**: Trained algorithms to predict default risk
6. **Deployed System**: Made predictions available in real-time

---

## Business Impact

### Quantifiable Benefits
- **Reduced Default Rate**: Model identifies high-risk customers before lending
- **Increased Revenue**: More customers qualify for credit with confidence
- **Operational Efficiency**: Automated decisions replace manual review
- **Regulatory Compliance**: Meets Basel II requirements

### Risk Management
- **Data-Driven Decisions**: Replace gut feeling with statistical evidence
- **Consistent Evaluation**: Every customer assessed by same criteria
- **Continuous Improvement**: Model can be retrained with new data

### Customer Experience
- **Instant Approval**: No waiting for credit decisions
- **Fair Assessment**: Objective criteria, no human bias
- **Personalized Terms**: Loan amount and duration based on individual risk

---

## Key Takeaways

1. **Every Task Has Purpose**: From theory to deployment, each step builds on the previous
2. **Data Quality Matters**: EDA and feature engineering are crucial for model success
3. **Business Context Drives Decisions**: Technical choices align with business goals
4. **End-to-End Solution**: Not just a model, but a complete production system

---

## Next Steps & Future Improvements

1. **Monitor Performance**: Track actual default rates vs predictions
2. **Model Retraining**: Update with new data quarterly
3. **A/B Testing**: Compare model decisions to traditional methods
4. **Feature Expansion**: Incorporate additional data sources (social media, payment history)
5. **Explainability**: Add SHAP values to explain individual predictions to customers
