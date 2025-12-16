"""
Exercise 4: What happens with stronger regularization?
Changed: max_depth = 4 -> 2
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
print("EXERCISE 4: Stronger Regularization (max_depth=2 vs 4)")
print("=" * 60)

# Different regularization levels
configs = [
    ("No limit", DecisionTreeClassifier(random_state=42)),
    ("max_depth=4", DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42)),
    ("max_depth=3", DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=42)),
    ("max_depth=2", DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=42)),
    ("max_depth=1", DecisionTreeClassifier(max_depth=1, min_samples_leaf=20, random_state=42)),
]

print(f"\nTraining samples: {len(X_train)}")
print(f"\n| Model          | Train Acc | Test Acc | Gap     | Verdict |")
print("|----------------|-----------|----------|---------|---------|")

for name, model in configs:
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    gap = train_acc - test_acc

    # Determine verdict
    if gap > 0.30:
        verdict = "Overfitting"
    elif train_acc < 0.55:
        verdict = "Underfitting"
    elif gap < 0.15 and test_acc > 0.50:
        verdict = "Good"
    else:
        verdict = "Moderate"

    print(f"| {name:14s} | {train_acc:.1%}     | {test_acc:.1%}    | {gap:+.1%}   | {verdict} |")

print("""
OBSERVATIONS:

1. As max_depth decreases:
   - Training accuracy _______________
   - Gap _______________
   - Test accuracy _______________

2. max_depth=1 (decision stump):
   - Only makes ONE split
   - Very high bias (underfitting)
   - Can only capture the single most important pattern

3. The "sweet spot" for this data appears to be: _______________

KEY INSIGHT:
Regularization is a dial, not a switch.
Too little = overfitting
Too much = underfitting
You tune it to find the balance.
""")
