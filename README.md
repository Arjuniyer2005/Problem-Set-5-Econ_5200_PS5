# Problem-Set-5-Econ_5200_PS5

# ECON 5200 — Problem Set 5: The Model They Want to Act On

## Overview

This project examines the difference between predicting customer churn and identifying customers whose churn can be prevented through discounts.

Using simulated customer data with randomized discount assignments, I compare traditional churn prediction with causal uplift modeling to evaluate which targeting strategy produces better retention outcomes.

## Project Files

- `Problem_Set_5_Econ_5200_PS5.ipynb` — Main notebook containing the simulation, modeling, evaluation, visualizations, written analysis, and engagement memo.
- `src/churn_pipeline.py` — Reusable churn prediction pipeline with evaluation functions and preprocessing-leakage checks.
- `ai-appendix.md` — Documentation of the AI-assisted uplift modeling process, including original prompts, responses, revisions, and explanations.

## Requirements

Python 3 and the following libraries:

- numpy
- pandas
- scipy
- scikit-learn
- matplotlib
- Jupyter Notebook

Install dependencies using:

```bash
pip install numpy pandas scipy scikit-learn matplotlib notebook
```

## How to Run

1. Open `Problem_Set_5_Econ_5200_PS5.ipynb` in Jupyter Notebook.
2. Restart the kernel and run all cells in order.
3. The notebook generates its own simulated dataset, so no external data files are required.
4. The Phase 3 cells create and test `src/churn_pipeline.py`.

To test the Python module independently, run:

```bash
python src/churn_pipeline.py
```

## Methodology

### Phase 1: Data Simulation and Model Development

I simulate 12,000 customers with different churn probabilities and discount responses. Discounts are randomly assigned to half the customers.

I compare logistic regression and random forest models using cross-validation, with preprocessing performed inside scikit-learn pipelines to prevent data leakage.

### Phase 2: Evaluation and Causal Identification

I evaluate the selected churn model using classification metrics, calibration, top-decile lift, and expected retention value.

I then examine why predicting churn is different from identifying customers who would respond to discounts.

### Phase 3: Reusable Pipeline

I create a Python module containing reusable functions for model construction, evaluation, and targeting-value calculations, along with a preprocessing-leakage test.

### Phase 4: Uplift Modeling

I implement two approaches:

- T-learner: Separate models for treated and untreated customers.
- S-learner: A single model that includes discount assignment as a feature.

I compare their targeting performance against churn-risk targeting and the true treatment effects recorded in the simulation.

## Key Assumptions

- Random seed: 42
- Simulated customers: 12,000
- Treatment probability: 50%
- True discount effects:
  - High-risk customers: 2 percentage points
  - Medium-risk customers: 16 percentage points
  - Low-risk customers: 0 percentage points
- Discount cost: USD 10 per customer
- Retained revenue horizon: 12 months

The initial financial evaluation assumes a 20% save rate. This is a hypothetical assumption, not an experimentally estimated treatment effect.

## Key Findings

The churn prediction model identifies customers at risk of cancelling, but those customers are not necessarily the most responsive to discounts.

Both uplift models substantially outperform risk-based targeting in the simulation. At a 10% targeting depth, the T-learner and S-learner generate 38.4 expected incremental retentions, compared with 4.8 under churn-risk targeting.

The findings support testing uplift-based retention strategies through randomized experimentation before deploying them in practice.
