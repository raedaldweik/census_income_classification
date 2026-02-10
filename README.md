# Census Income Prediction (> $50K)

## Project Overview
This project analyzes anonymized U.S. Census data to identify demographic and employment-related
factors associated with earning more than $50,000 annually.

The objective is not only to build an accurate predictive model, but to demonstrate a clear,
interpretable, and reproducible data science workflow suitable for customer-facing analytics
engagements.

---

## Repository Structure

├── data/
│ ├── census_income_learn.csv
│ ├── census_income_test.csv
│ └── census_income_metadata.txt
├── notebooks/
│ └── 01_eda.ipynb
├── outputs/
│ ├── figures/
│ ├── tables/
│ └── model/
├── src/
│ ├── preprocess.py
│ ├── train.py
│ ├── predict.py
│ ├── evaluate.py
│ ├── explain.py
│ └── settings.py
├── slides/
│ └── Stakeholder_deck.pdf
├── requirements.txt
└── README.md



---

## Methodology

### 1. Exploratory Data Analysis
- Identified strong class imbalance (~6% high-income)
- Cleaned missing and non-informative values
- Reduced multicollinearity and redundant features
- Validated meaningful signal across education, employment stability, and capital income

### 2. Feature Engineering
- Age grouped into interpretable bins
- Employment intensity flags (full-year vs part-year)
- Education mapped into ordered tiers
- Foreign-born indicator introduced

### 3. Modeling
- Baseline interpretable model used for validation
- Final model: Histogram-based Gradient Boosting
- Threshold optimized for F1 score on validation data
- No tuning performed on test set

### 4. Evaluation (Test Set)
- ROC-AUC: 0.955
- PR-AUC: 0.686
- High-income F1-score: 0.622

The close alignment between validation and test metrics indicates strong generalization.

### 5. Explainability
- Permutation importance used to quantify feature impact
- Most influential drivers:
  - Age
  - Weeks worked per year
  - Capital gains
  - Education tier
  - Tax filing status

---

## Key Takeaways
- Predicting rare outcomes requires balancing recall and precision, not optimizing accuracy alone
- Employment continuity and education level are stronger indicators than occupation titles alone
- Threshold selection should be treated as a business decision

---

## Next Steps
- Integrate geographic indicators
- Introduce interaction constraints for fairness analysis
- Deploy model behind an API or dashboard interface
