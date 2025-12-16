# ML for Trading Learning Path

## Overview

Interactive course for learning ML concepts applied to trading signals from YouTube sentiment data.

**The problem:** YouTube financial channels make stock predictions. Some are reliable, some aren't. Can ML predict which channels to trust, and when?

**The approach:**
- XGBoost for contextual features (market conditions, channel history)
- LSTM for temporal patterns (streaks, momentum in accuracy)

**Background assumed:** Stats (hypothesis testing, confidence levels, linear regression), Python/pandas, some PyTorch exposure.

---

## Progress

- [x] Module 1: ML Foundations
- [ ] Module 2: Decision Trees
- [ ] Module 3: Ensemble Methods (XGBoost)
- [ ] Module 4: Feature Engineering
- [ ] Module 5: Financial ML Validation
- [ ] Module 6: Neural Network Basics
- [ ] Module 7: Sequence Models (LSTM)
- [ ] Module 8: Integration & Final Project

---

## Module 1: ML Foundations [COMPLETED]

**What you learn:** How ML differs from traditional statistics, the fundamental concepts that apply to ALL ML models.

| Lesson | Topic | Summary |
|--------|-------|---------|
| 1.0 | ML vs Statistics | ML focuses on prediction accuracy, statistics on understanding relationships. ML augments statistical intuition. |
| 1.1 | Classification vs Regression | Classification predicts categories (yes/no), regression predicts numbers. Problem framing is a choice. |
| 1.2 | Train/Test Splits | Hold out data to evaluate generalization. Validation = practice exam, Test = final exam (touch once). |
| 1.3 | Overfitting/Underfitting | Too complex = memorizes noise. Too simple = misses patterns. Watch the train-test gap. |
| 1.4 | Bias-Variance Tradeoff | Limited data limits what you can learn. Data points per feature ratio matters. |
| 1.5 | Hands-on | Built logistic regression and decision tree, observed overfitting in action. |

---

## Module 2: Decision Trees

**What you learn:** How tree-based models work internally. Foundation for understanding XGBoost.

| Lesson | Topic | Summary |
|--------|-------|---------|
| 2.0 | How Trees Split | Trees ask yes/no questions to partition data. Each split maximizes separation of classes. |
| 2.1 | Information Gain & Gini | Mathematical criteria for choosing splits. Gini = purity measure. Information gain = entropy reduction. |
| 2.2 | Controlling Overfitting | max_depth, min_samples_leaf, pruning. Trees without limits memorize everything. |
| 2.3 | Hands-on | Visualize tree decisions, tune regularization parameters. |

---

## Module 3: Ensemble Methods (XGBoost)

**What you learn:** Why combining weak models beats single strong models. XGBoost for dynamic channel weighting.

| Lesson | Topic | Summary |
|--------|-------|---------|
| 3.0 | Bagging & Random Forests | Train many trees on random subsets, average predictions. Reduces variance. |
| 3.1 | Boosting | Train trees sequentially, each fixing previous errors. Reduces bias. |
| 3.2 | XGBoost Internals | Regularization, learning rate, tree depth. Key hyperparameters to tune. |
| 3.3 | Hands-on | Train XGBoost on channel prediction data, interpret feature importance. |

---

## Module 4: Feature Engineering

**What you learn:** How to transform raw data into useful model inputs. Often more important than algorithm choice.

| Lesson | Topic | Summary |
|--------|-------|---------|
| 4.0 | Feature Types | Numerical, categorical, temporal. Different types need different handling. |
| 4.1 | Scaling & Normalization | When to standardize (mean=0, std=1) vs normalize (0-1). Tree models don't care, neural nets do. |
| 4.2 | Categorical Encoding | One-hot, label encoding, target encoding. How to represent "tech sector" as numbers. |
| 4.3 | Time-Series Features | Rolling windows, lags, momentum. Extract "accuracy over last 30 days" from raw data. |
| 4.4 | Feature Selection | Correlation analysis, importance scores. Remove noise, keep signal. |
| 4.5 | Hands-on | Engineer features for the case study: channel features, market context, video features. |

---

## Module 5: Financial ML Validation

**What you learn:** Why standard ML validation fails for trading. How to properly test if your model would have worked.

| Lesson | Topic | Summary |
|--------|-------|---------|
| 5.0 | Why Random Splits Fail | Can't use future data to predict past. Time ordering matters in finance. |
| 5.1 | Time-Series CV | Walk-forward splits. Train on past, test on future, slide window forward. |
| 5.2 | Walk-Forward Validation | Expanding window backtesting. Simulates real trading decisions. |
| 5.3 | Look-Ahead Bias | Subtle ways you accidentally use future info. Survival bias, data snooping. |
| 5.4 | Financial Metrics | Sharpe ratio (risk-adjusted return), max drawdown, win rate. Accuracy alone misleads. |
| 5.5 | Hands-on | Build validation framework for the trading signal system. |

---

## Module 6: Neural Network Basics

**What you learn:** How neural networks work. Foundation for understanding LSTM.

| Lesson | Topic | Summary |
|--------|-------|---------|
| 6.0 | Perceptron to MLP | Single neuron = weighted sum + activation. Stack layers = multi-layer perceptron. |
| 6.1 | Activation Functions | ReLU, sigmoid, tanh. Non-linearity lets networks learn complex patterns. |
| 6.2 | Backpropagation | How networks learn. Compute error, flow gradients backward, update weights. |
| 6.3 | Loss Functions | MSE for regression, cross-entropy for classification. What the network optimizes. |
| 6.4 | PyTorch Fundamentals | Tensors, autograd, nn.Module. The building blocks. |
| 6.5 | Hands-on | Build simple classifier in PyTorch. |

---

## Module 7: Sequence Models (LSTM)

**What you learn:** How to model sequential patterns. LSTM for temporal accuracy patterns.

| Lesson | Topic | Summary |
|--------|-------|---------|
| 7.0 | Why Sequences Are Special | Order matters. "correct, correct, wrong" != "wrong, correct, correct" for prediction. |
| 7.1 | RNN & Vanishing Gradients | Basic RNNs forget long-term patterns. Gradients shrink through time. |
| 7.2 | LSTM Architecture | Gates control information flow. Forget gate, input gate, output gate. Remembers long sequences. |
| 7.3 | Preparing Sequential Data | Sliding windows. Turn [a,b,c,d,e] into [(a,b,c)->d, (b,c,d)->e]. |
| 7.4 | Hands-on | LSTM to predict channel accuracy from sequence of past predictions. |

---

## Module 8: Integration & Final Project

**What you learn:** Combining everything into a working trading signal system.

| Lesson | Topic | Summary |
|--------|-------|---------|
| 8.0 | Combining Models | XGBoost for context features + LSTM for sequences. Ensemble strategies. |
| 8.1 | Ensemble Strategies | Averaging, stacking, when to use each. |
| 8.2 | A/B Testing | Compare ML model vs weighted voting baseline. |
| 8.3 | Final Project | Full pipeline: features -> XGBoost + LSTM -> ensemble -> trading signals. |

---

## File Locations

- **Curriculum:** `CURRICULUM.md` (this file)
- **Lesson notes:** `lessons/`
- **Code exercises:** `notebooks/`

## To Resume

Tell Claude: "Let's continue the ML curriculum from Module X"
