# Module 1: Explorations

Side quests and deeper dives that came up during Module 1.

---

## The Curse of Dimensionality

**Question:** "Aren't features derived from data? Does that mean I can only make limited conclusions from raw data?"

This came up when discussing the data points per feature ratio in Module 1.4.

**Key insight:** Data points (rows) and features (columns) are fundamentally different:
- **Data points** are independent observations to learn from
- **Features** are dimensions of the input space

The amount of data limits what you can reliably learn. With limited data, you can only detect strong, simple patterns. Trying to detect complex patterns with limited data means fitting noise.

**Rule of thumb:**
| Ratio | Risk Level |
|-------|------------|
| > 50:1 | Safe |
| 10-50:1 | Moderate, use regularization |
| < 10:1 | Danger zone |
| 1:1 | Memorization, not learning |

This is why feature engineering matters - pick the right 5-10 features that carry signal, don't throw in 50 hoping the model figures it out.

---

## Where Do Labels Come From?

**Question:** "In real life, probability correct ratios would come from where?"

This came up when walking through the synthetic data generation in Module 1.5.

**Key insight:** In synthetic data, we define the relationship:
```
probability_correct = 0.3 + 0.4*accuracy + ...
```

In real data, you don't have a formula - you have outcomes:
1. What the channel predicted: "AAPL will go up"
2. What actually happened: AAPL went up 3%
3. Label: `correct = 1` if prediction matched outcome

```python
data['correct'] = (
    ((data['sentiment'] == 'bullish') & (data['price_later'] > data['price_at_prediction'])) |
    ((data['sentiment'] == 'bearish') & (data['price_later'] < data['price_at_prediction']))
).astype(int)
```

The model's job is to DISCOVER relationships from patterns in features. You never know for sure if a pattern is real or noise - that's why validation is critical.
