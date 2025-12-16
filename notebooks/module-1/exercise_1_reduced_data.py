"""
Exercise 1: What happens with limited data?
Changed: n_samples = 500 -> 50
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

np.random.seed(42)

# CHANGE: Only 50 samples instead of 500
n_samples = 50

data = pd.DataFrame({
    'accuracy_30d': np.random.uniform(0.4, 0.9, n_samples),
    'vix': np.random.uniform(10, 35, n_samples),
    'days_since_last': np.random.randint(1, 30, n_samples),
    'monthly_volume': np.random.randint(5, 50, n_samples),
    'sentiment_strength': np.random.uniform(0.5, 1.0, n_samples),
})

probability_correct = (
    0.3 + 0.4 * data['accuracy_30d'] + -0.005 * data['vix'] +
    0.1 * data['sentiment_strength'] + np.random.normal(0, 0.15, n_samples)
)
probability_correct = np.clip(probability_correct, 0, 1)
data['correct'] = (np.random.random(n_samples) < probability_correct).astype(int)

X = data.drop('correct', axis=1)
y = data['correct']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("=" * 60)
print("EXERCISE 1: Reduced Data (50 samples vs 500)")
print("=" * 60)
print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Features: 5")
print(f"Data points per feature ratio: {len(X_train)/5:.1f}:1")

# Logistic Regression
simple_model = LogisticRegression(random_state=42, max_iter=1000)
simple_model.fit(X_train, y_train)
train_acc_simple = accuracy_score(y_train, simple_model.predict(X_train))
test_acc_simple = accuracy_score(y_test, simple_model.predict(X_test))

# Unrestricted Decision Tree
complex_model = DecisionTreeClassifier(random_state=42)
complex_model.fit(X_train, y_train)
train_acc_complex = accuracy_score(y_train, complex_model.predict(X_train))
test_acc_complex = accuracy_score(y_test, complex_model.predict(X_test))

# Regularized Decision Tree
reg_model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)
reg_model.fit(X_train, y_train)
train_acc_reg = accuracy_score(y_train, reg_model.predict(X_train))
test_acc_reg = accuracy_score(y_test, reg_model.predict(X_test))

print(f"""
Results with LIMITED DATA (50 samples):

| Model                    | Train Acc | Test Acc | Gap    |
|--------------------------|-----------|----------|--------|
| Logistic Regression      | {train_acc_simple:.1%}     | {test_acc_simple:.1%}    | {train_acc_simple - test_acc_simple:+.1%}  |
| Decision Tree (no limit) | {train_acc_complex:.1%}    | {test_acc_complex:.1%}    | {train_acc_complex - test_acc_complex:+.1%}  |
| Decision Tree (limited)  | {train_acc_reg:.1%}     | {test_acc_reg:.1%}    | {train_acc_reg - test_acc_reg:+.1%}  |

Compare to ORIGINAL (500 samples):

| Model                    | Train Acc | Test Acc | Gap    |
|--------------------------|-----------|----------|--------|
| Logistic Regression      | 63.7%     | 55.0%    | +8.7%  |
| Decision Tree (no limit) | 100.0%    | 51.0%    | +49.0% |
| Decision Tree (limited)  | 66.8%     | 50.0%    | +16.8% |

OBSERVATION: With less data, _________________________________
""")
