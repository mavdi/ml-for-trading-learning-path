"""
Module 1.5: First ML Model with Scikit-learn

This script demonstrates the core ML workflow using synthetic data
that mimics the case study structure (YouTube channel -> trading signals).

Concepts covered:
- Creating train/test splits
- Fitting a model
- Evaluating on held-out data
- Observing overfitting vs good generalization
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Set random seed for reproducibility
np.random.seed(42)

# =============================================================================
# STEP 1: Create Synthetic Data (mimicking the case study)
# =============================================================================

n_samples = 500  # 500 video predictions

# Features that might predict whether a channel's call is correct
data = pd.DataFrame({
    # Channel's historical accuracy (last 30 days)
    'accuracy_30d': np.random.uniform(0.4, 0.9, n_samples),

    # Market volatility (VIX-like)
    'vix': np.random.uniform(10, 35, n_samples),

    # Days since channel's last video
    'days_since_last': np.random.randint(1, 30, n_samples),

    # Channel's prediction volume (videos per month)
    'monthly_volume': np.random.randint(5, 50, n_samples),

    # Sentiment strength (how confident was the call)
    'sentiment_strength': np.random.uniform(0.5, 1.0, n_samples),
})

# Create target variable with realistic relationship
# Higher accuracy_30d and lower vix = more likely correct
# This is a simplified version of what real patterns might look like
probability_correct = (
    0.3 +  # base probability
    0.4 * data['accuracy_30d'] +  # historical accuracy matters
    -0.005 * data['vix'] +  # high volatility = harder to predict
    0.1 * data['sentiment_strength'] +  # confident calls slightly better
    np.random.normal(0, 0.15, n_samples)  # noise
)
probability_correct = np.clip(probability_correct, 0, 1)
data['correct'] = (np.random.random(n_samples) < probability_correct).astype(int)

print("=" * 60)
print("STEP 1: Data Overview")
print("=" * 60)
print(f"\nDataset shape: {data.shape[0]} rows, {data.shape[1]} columns")
print(f"\nFeatures: {list(data.columns[:-1])}")
print(f"Target: 'correct' (1 = prediction was right, 0 = wrong)")
print(f"\nTarget distribution:")
print(data['correct'].value_counts(normalize=True))
print(f"\nFirst few rows:")
print(data.head())

# =============================================================================
# STEP 2: Train/Test Split
# =============================================================================

print("\n" + "=" * 60)
print("STEP 2: Train/Test Split")
print("=" * 60)

# Separate features (X) and target (y)
X = data.drop('correct', axis=1)
y = data['correct']

# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,  # 20% held out for testing
    random_state=42  # for reproducibility
)

print(f"\nTraining set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")
print(f"Ratio: {len(X_train)}/{len(X_test)} = {len(X_train)/len(X_test):.1f}:1")

# =============================================================================
# STEP 3: Train a Simple Model (Logistic Regression)
# =============================================================================

print("\n" + "=" * 60)
print("STEP 3: Train Simple Model (Logistic Regression)")
print("=" * 60)

# Create and train the model
simple_model = LogisticRegression(random_state=42)
simple_model.fit(X_train, y_train)

# Predict on both sets
train_pred_simple = simple_model.predict(X_train)
test_pred_simple = simple_model.predict(X_test)

# Calculate accuracy
train_acc_simple = accuracy_score(y_train, train_pred_simple)
test_acc_simple = accuracy_score(y_test, test_pred_simple)

print(f"\nLogistic Regression Results:")
print(f"  Training accuracy: {train_acc_simple:.1%}")
print(f"  Test accuracy:     {test_acc_simple:.1%}")
print(f"  Gap:               {train_acc_simple - test_acc_simple:.1%}")
print(f"\n  Interpretation: Small gap = good generalization")

# =============================================================================
# STEP 4: Train a Complex Model (Deep Decision Tree - will overfit)
# =============================================================================

print("\n" + "=" * 60)
print("STEP 4: Train Complex Model (Unrestricted Decision Tree)")
print("=" * 60)

# Decision tree with no restrictions - will overfit
complex_model = DecisionTreeClassifier(random_state=42)  # no max_depth limit
complex_model.fit(X_train, y_train)

# Predict on both sets
train_pred_complex = complex_model.predict(X_train)
test_pred_complex = complex_model.predict(X_test)

# Calculate accuracy
train_acc_complex = accuracy_score(y_train, train_pred_complex)
test_acc_complex = accuracy_score(y_test, test_pred_complex)

print(f"\nUnrestricted Decision Tree Results:")
print(f"  Training accuracy: {train_acc_complex:.1%}")
print(f"  Test accuracy:     {test_acc_complex:.1%}")
print(f"  Gap:               {train_acc_complex - test_acc_complex:.1%}")
print(f"\n  Interpretation: Large gap = OVERFITTING!")
print(f"  The model memorized training data but doesn't generalize.")

# =============================================================================
# STEP 5: Train a Regularized Model (Constrained Decision Tree)
# =============================================================================

print("\n" + "=" * 60)
print("STEP 5: Train Regularized Model (Constrained Decision Tree)")
print("=" * 60)

# Decision tree with constraints - prevents overfitting
regularized_model = DecisionTreeClassifier(
    max_depth=4,       # limit tree depth
    min_samples_leaf=20,  # require minimum samples per leaf
    random_state=42
)
regularized_model.fit(X_train, y_train)

# Predict on both sets
train_pred_reg = regularized_model.predict(X_train)
test_pred_reg = regularized_model.predict(X_test)

# Calculate accuracy
train_acc_reg = accuracy_score(y_train, train_pred_reg)
test_acc_reg = accuracy_score(y_test, test_pred_reg)

print(f"\nConstrained Decision Tree Results:")
print(f"  Training accuracy: {train_acc_reg:.1%}")
print(f"  Test accuracy:     {test_acc_reg:.1%}")
print(f"  Gap:               {train_acc_reg - test_acc_reg:.1%}")
print(f"\n  Interpretation: Smaller gap, better generalization!")

# =============================================================================
# STEP 6: Summary Comparison
# =============================================================================

print("\n" + "=" * 60)
print("STEP 6: Summary - Comparing All Models")
print("=" * 60)

print(f"""
| Model                    | Train Acc | Test Acc | Gap    | Diagnosis        |
|--------------------------|-----------|----------|--------|------------------|
| Logistic Regression      | {train_acc_simple:.1%}     | {test_acc_simple:.1%}    | {train_acc_simple - test_acc_simple:.1%}   | Good fit         |
| Decision Tree (no limit) | {train_acc_complex:.1%}    | {test_acc_complex:.1%}    | {train_acc_complex - test_acc_complex:.1%}  | Overfitting      |
| Decision Tree (limited)  | {train_acc_reg:.1%}     | {test_acc_reg:.1%}    | {train_acc_reg - test_acc_reg:.1%}   | Good fit         |

Key Takeaways:
1. The unrestricted tree got 100% on training (memorized it!) but worse on test
2. Constraining the tree (regularization) reduced overfitting
3. Simple logistic regression actually generalized well
4. Always compare train vs test accuracy to diagnose overfitting
""")

# =============================================================================
# STEP 7: What the Model Learned (Feature Importance)
# =============================================================================

print("\n" + "=" * 60)
print("STEP 7: What Did the Model Learn?")
print("=" * 60)

# Logistic regression coefficients
print("\nLogistic Regression Coefficients:")
for feature, coef in zip(X.columns, simple_model.coef_[0]):
    direction = "+" if coef > 0 else ""
    print(f"  {feature:20s}: {direction}{coef:.3f}")

print("""
Interpretation:
- Positive coefficient = higher value -> more likely correct
- accuracy_30d has high positive coefficient (as expected!)
- vix has negative coefficient (high volatility = harder to predict)

This matches how we generated the data - the model found the real patterns!
""")

# =============================================================================
# EXERCISES FOR YOU
# =============================================================================

print("\n" + "=" * 60)
print("EXERCISES")
print("=" * 60)
print("""
Try these modifications to build intuition:

1. REDUCE DATA: Change n_samples to 50. What happens to overfitting?

2. ADD NOISE FEATURES: Add random features that have no relationship to target:
   data['random_feature'] = np.random.random(n_samples)
   Does the overfit model use them? Does the simple model?

3. CHANGE SPLIT RATIO: Try 50/50 split instead of 80/20.
   What happens to the gap?

4. MORE REGULARIZATION: Try max_depth=2 on the decision tree.
   Does test accuracy improve or get worse?

Run this script, then modify and re-run to see the effects!
""")
