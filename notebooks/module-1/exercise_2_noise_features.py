"""
Exercise 2: What happens when we add noise features?
Added: 5 random features with NO relationship to target
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

np.random.seed(42)
n_samples = 500

data = pd.DataFrame({
    # Real features (have relationship to target)
    'accuracy_30d': np.random.uniform(0.4, 0.9, n_samples),
    'vix': np.random.uniform(10, 35, n_samples),
    'days_since_last': np.random.randint(1, 30, n_samples),
    'monthly_volume': np.random.randint(5, 50, n_samples),
    'sentiment_strength': np.random.uniform(0.5, 1.0, n_samples),

    # ADDED: Pure noise features (NO relationship to target)
    'noise_1': np.random.random(n_samples),
    'noise_2': np.random.random(n_samples),
    'noise_3': np.random.random(n_samples),
    'noise_4': np.random.random(n_samples),
    'noise_5': np.random.random(n_samples),
})

# Target still only depends on accuracy_30d, vix, sentiment_strength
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
print("EXERCISE 2: Added Noise Features (5 real + 5 noise = 10 total)")
print("=" * 60)
print(f"\nTraining samples: {len(X_train)}")
print(f"Features: {len(X.columns)} (5 real + 5 noise)")
print(f"Data points per feature ratio: {len(X_train)/len(X.columns):.1f}:1")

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

print(f"""
Results with NOISE FEATURES:

| Model                    | Train Acc | Test Acc | Gap    |
|--------------------------|-----------|----------|--------|
| Logistic Regression      | {train_acc_simple:.1%}     | {test_acc_simple:.1%}    | {train_acc_simple - test_acc_simple:+.1%}  |
| Decision Tree (no limit) | {train_acc_complex:.1%}    | {test_acc_complex:.1%}    | {train_acc_complex - test_acc_complex:+.1%}  |

Compare to ORIGINAL (5 features, no noise):

| Model                    | Train Acc | Test Acc | Gap    |
|--------------------------|-----------|----------|--------|
| Logistic Regression      | 63.7%     | 55.0%    | +8.7%  |
| Decision Tree (no limit) | 100.0%    | 51.0%    | +49.0% |
""")

# Show what coefficients the model learned
print("What did Logistic Regression learn?")
print("-" * 50)
for feature, coef in sorted(zip(X.columns, simple_model.coef_[0]), key=lambda x: abs(x[1]), reverse=True):
    marker = " <-- NOISE" if feature.startswith('noise') else ""
    print(f"  {feature:20s}: {coef:+.3f}{marker}")

print("""
OBSERVATION:
- Did the simple model ignore noise features? _______________
- Did noise features hurt performance? _______________
""")
