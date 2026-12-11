## AI Interaction Transcript

**Model and date:**  
ChatGPT (GPT-6), December 10, 2026

**Version 1 prompt:**

[Prep] Act as a data scientist who has deployed uplift models for retention targeting and has seen them fail.

[Request] I have a churn model and simulated data where the true response to a discount is heterogeneous and uncorrelated with churn risk, and the discount was given at random to half the customers. Implement a two-model uplift estimator (a T-learner) -- separate models for treated and control, differenced -- and a single-model S-learner alternative -- one model with the discount as a feature, scored with it switched on and off -- then produce a Qini curve comparing both against targeting by predicted churn risk.

[Iterate] scikit-learn and numpy. Reuse my feature matrix and my recorded true uplift so I can score the estimators against truth.

[Mechanism Check] Explain what data an uplift model REQUIRES that a churn model does not, and why fitting one on purely observational data does not solve the identification problem I described.

[Evaluate] On my data, how much better is uplift targeting than risk targeting, and do the two estimators recover the true heterogeneity or just noise?

**Reply:**

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Use your existing feature matrix, churn outcome,
# discount assignment and recorded true uplift.
X = np.asarray(X)
y = np.asarray(y)
T = np.asarray(discount)
tau_true = np.asarray(true_uplift)

# Reuse your existing train/test indices if already defined.
train_idx, test_idx = train_test_split(
    np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=T
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
T_train, T_test = T[train_idx], T[test_idx]
tau_test = tau_true[test_idx]


# ============================================================
# 1. T-LEARNER
# ============================================================

model_control = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=50,
    random_state=42,
    n_jobs=-1
)

model_treated = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=50,
    random_state=42,
    n_jobs=-1
)

# Fit separate models for treated and untreated customers.
model_control.fit(X_train[T_train == 0], y_train[T_train == 0])
model_treated.fit(X_train[T_train == 1], y_train[T_train == 1])

# Predict churn under both treatment conditions.
p_control = model_control.predict_proba(X_test)[:, 1]
p_treated = model_treated.predict_proba(X_test)[:, 1]

# Positive uplift means the discount reduces churn.
uplift_t = p_control - p_treated


# ============================================================
# 2. S-LEARNER
# ============================================================

# Include treatment assignment as an additional feature.
X_train_s = np.column_stack([X_train, T_train])

model_s = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=50,
    random_state=42,
    n_jobs=-1
)

model_s.fit(X_train_s, y_train)

# Score every customer with treatment switched off and on.
X_test_control = np.column_stack([
    X_test, np.zeros(len(X_test))
])

X_test_treated = np.column_stack([
    X_test, np.ones(len(X_test))
])

p_control_s = model_s.predict_proba(X_test_control)[:, 1]
p_treated_s = model_s.predict_proba(X_test_treated)[:, 1]

uplift_s = p_control_s - p_treated_s


# ============================================================
# 3. CHURN-RISK TARGETING BASELINE
# ============================================================

# Reuse your existing fitted churn model, provided it was
# trained on the same training observations.
risk_scores = best_model.predict_proba(X_test)[:, 1]


# ============================================================
# 4. QINI CURVES
# ============================================================

def qini_curve(scores, y, treatment, propensity=0.5):
    """Cumulative incremental retention using known propensity."""

    order = np.argsort(-scores, kind="stable")

    y_sorted = y[order]
    t_sorted = treatment[order]

    incremental_retention = (
        (1 - t_sorted) * y_sorted / (1 - propensity)
        - t_sorted * y_sorted / propensity
    )

    gain = np.concatenate([
        [0], np.cumsum(incremental_retention)
    ])

    fraction = np.linspace(0, 1, len(y) + 1)

    return fraction, gain


scores = {
    "T-learner": uplift_t,
    "S-learner": uplift_s,
    "Churn-risk targeting": risk_scores
}

colors = {
    "T-learner": "blue",
    "S-learner": "green",
    "Churn-risk targeting": "red"
}

plt.figure(figsize=(10, 6))

qini_areas = {}

for name, score in scores.items():

    fraction, gain = qini_curve(score, y_test, T_test)

    random_gain = fraction * gain[-1]

    qini_areas[name] = np.trapezoid(
        (gain - random_gain) / len(y_test), fraction
    )

    plt.plot(
        fraction * 100, gain,
        label=name,
        color=colors[name]
    )

plt.plot(
    fraction * 100, random_gain,
    "--", color="gray",
    label="Random targeting"
)

plt.xlabel("Percentage of customers targeted")
plt.ylabel("Cumulative incremental customers retained")
plt.title("Qini Curve: Uplift vs. Churn-Risk Targeting")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print("Qini coefficients:")
for name, area in qini_areas.items():
    print(f"{name}: {area:.4f}")


# ============================================================
# 5. EVALUATE AGAINST RECORDED TRUE UPLIFT
# ============================================================

def evaluate_uplift(predicted, actual):
    """Measure recovery of true treatment-effect heterogeneity."""

    correlation = (
        np.corrcoef(predicted, actual)[0, 1]
        if np.std(predicted) > 1e-12
        and np.std(actual) > 1e-12
        else np.nan
    )

    return {
        "Correlation with true uplift": correlation,
        "PEHE (RMSE)": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "Mean predicted uplift": np.mean(predicted),
        "Predicted uplift SD": np.std(predicted)
    }


evaluation = pd.DataFrame({
    "T-learner": evaluate_uplift(uplift_t, tau_test),
    "S-learner": evaluate_uplift(uplift_s, tau_test),
    "Constant-effect benchmark": evaluate_uplift(
        np.full(len(tau_test), tau_test.mean()),
        tau_test
    )
}).T

print("\nTreatment Effect Recovery")
print(evaluation.round(4))

print(f"\nMean true uplift: {tau_test.mean():.4f}")
print(f"True uplift SD: {tau_test.std():.4f}")

print(
    "Correlation between churn-risk scores and true uplift:",
    round(np.corrcoef(risk_scores, tau_test)[0, 1], 4)
)


# ============================================================
# 6. TRUE CUMULATIVE UPLIFT CURVES
# ============================================================

def true_gain_curve(scores, true_uplift):
    order = np.argsort(-scores, kind="stable")

    return np.concatenate([
        [0], np.cumsum(true_uplift[order])
    ])


all_scores = {
    **scores,
    "Oracle (perfect targeting)": tau_test
}

plt.figure(figsize=(10, 6))

fraction = np.linspace(0, 1, len(tau_test) + 1)

for name, score in all_scores.items():

    gain = true_gain_curve(score, tau_test)

    plt.plot(
        fraction * 100,
        gain,
        label=name
    )

plt.plot(
    fraction * 100,
    fraction * tau_test.sum(),
    "--",
    color="gray",
    label="Random targeting"
)

plt.xlabel("Percentage of customers targeted")
plt.ylabel("True expected incremental customers retained")
plt.title("Targeting Performance Against Known Simulation Truth")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 7. COMPARE TARGETING PERFORMANCE AT DIFFERENT DEPTHS
# ============================================================

rows = []

for depth in [0.10, 0.20, 0.30, 0.50]:

    k = max(1, int(len(tau_test) * depth))

    risk_indices = np.argsort(-risk_scores)[:k]
    risk_gain = tau_test[risk_indices].sum()

    for name, score in all_scores.items():

        top_indices = np.argsort(-score)[:k]

        expected_retained = tau_test[top_indices].sum()

        rows.append({
            "Targeting depth": f"{depth:.0%}",
            "Method": name,
            "Customers targeted": k,
            "Expected customers retained": expected_retained,
            "Average true uplift": tau_test[top_indices].mean(),
            "Additional retention vs risk": (
                expected_retained - risk_gain
            ),
            "Improvement vs risk (%)": (
                100 * (expected_retained - risk_gain) / risk_gain
                if risk_gain > 0 else np.nan
            )
        })

targeting_results = pd.DataFrame(rows)

print("\nTargeting Performance")
print(targeting_results.round(4).to_string(index=False))


# ============================================================
# 8. HETEROGENEITY RECOVERY DIAGNOSTIC
# ============================================================

constant_rmse = np.std(tau_test)

for name, predicted in [
    ("T-learner", uplift_t),
    ("S-learner", uplift_s)
]:

    rmse = np.sqrt(mean_squared_error(tau_test, predicted))

    correlation = (
        np.corrcoef(predicted, tau_test)[0, 1]
        if np.std(predicted) > 1e-12
        and np.std(tau_test) > 1e-12
        else np.nan
    )

    print(f"\n{name}")
    print(f"Correlation with truth: {correlation:.4f}")
    print(f"PEHE: {rmse:.4f}")
    print(f"Constant-effect benchmark RMSE: {constant_rmse:.4f}")

    if rmse < constant_rmse:
        print("Improves on the constant-effect benchmark.")
    else:
        print("Does not improve on the constant-effect benchmark.")

    print(
        "Ranking ability and treatment-effect estimation accuracy "
        "should be assessed separately using the true gain curves."
    )
```

**Version 2 prompt:**

Revise your previous implementation to work with my actual ECON 5200 notebook.

My data is stored in a pandas DataFrame called `df`. The relevant columns are:

- `discount`: randomized treatment assignment (0 or 1).
- `churn`: observed binary outcome.
- `true_uplift`: actual reduction in churn probability caused by the discount.
- `segment`: categorical customer segment.
- `region`: categorical geographic feature.
- `tenure_months`, `monthly_usage`, `support_tickets`, `late_payments`, and `monthly_fee`: numerical predictors.

I already have `feature_cols`, `X_train`, `X_test`, `y_train`, `y_test`, `best_model`, and `preprocessor` from earlier steps.

Correct the following issues:

1. Preserve the pandas DataFrame rather than converting categorical features to a NumPy array.
2. Use the preprocessing pipeline to handle missing values and categorical variables, fitting preprocessing only on training observations.
3. Retrieve treatment assignment and true uplift from `df` using the original train/test indices.
4. Do not overwrite variables from my earlier notebook.
5. Fit the T-learner and S-learner using randomized treatment assignments and observed churn outcomes.
6. Use the previously fitted `best_model` for risk targeting on the existing held-out test set.
7. Produce Qini curves comparing both uplift models with risk targeting, as well as a comparison against the recorded true uplift.
8. Report performance at 10%, 20%, 30%, and 50% targeting depths.
9. Compare treatment-effect prediction error with a constant-effect benchmark and determine whether the models recovered meaningful heterogeneity or mostly fitted noise.

Use scikit-learn, NumPy, pandas, and Matplotlib. Keep the code simple and consistent with the rest of my notebook. Do not include excessive comments or decorative section dividers.

After the code, briefly explain what additional data uplift modeling requires, why observational treatment assignment can create confounding, and how to interpret the results against the known simulation truth.

**Reply:**

```python
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Retrieve treatment assignment and truth using the existing split
uplift_X_train = X_train[feature_cols].copy()
uplift_X_test = X_test[feature_cols].copy()

T_train = df.loc[X_train.index, "discount"].to_numpy()
T_test = df.loc[X_test.index, "discount"].to_numpy()

tau_test = df.loc[X_test.index, "true_uplift"].to_numpy()

uplift_y_train = np.asarray(y_train).ravel()
uplift_y_test = np.asarray(y_test).ravel()

def make_uplift_model(preprocessing):
    return Pipeline([
        ("preprocessor", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=50,
            random_state=42,
            n_jobs=-1
        ))
    ])


# T-learner
model_control = make_uplift_model(clone(preprocessor))
model_treated = make_uplift_model(clone(preprocessor))

model_control.fit(
    uplift_X_train.iloc[T_train == 0],
    uplift_y_train[T_train == 0]
)

model_treated.fit(
    uplift_X_train.iloc[T_train == 1],
    uplift_y_train[T_train == 1]
)

p_control = model_control.predict_proba(uplift_X_test)[:, 1]
p_treated = model_treated.predict_proba(uplift_X_test)[:, 1]

uplift_t = p_control - p_treated


# S-learner
X_train_s = uplift_X_train.assign(discount=T_train)
X_test_s0 = uplift_X_test.assign(discount=0)
X_test_s1 = uplift_X_test.assign(discount=1)

s_preprocessor = ColumnTransformer([
    ("features", clone(preprocessor), list(feature_cols)),
    ("treatment", "passthrough", ["discount"])
])

model_s = make_uplift_model(s_preprocessor)
model_s.fit(X_train_s, uplift_y_train)

uplift_s = (
    model_s.predict_proba(X_test_s0)[:, 1]
    - model_s.predict_proba(X_test_s1)[:, 1]
)


# Existing churn-risk model
risk_scores = best_model.predict_proba(X_test)[:, 1]

uplift_scores = {
    "Churn-risk targeting": risk_scores,
    "T-learner": uplift_t,
    "S-learner": uplift_s
}

# Reproducible random tie-breaking
uplift_permutation = np.random.default_rng(42).permutation(len(X_test))

def uplift_rank(scores):
    return uplift_permutation[
        np.argsort(-scores[uplift_permutation], kind="stable")
    ]


# Qini curves using randomized treatment assignment
def qini_curve(scores, outcomes, treatment, propensity=0.5):
    order = uplift_rank(scores)

    incremental_retention = (
        (1 - treatment[order]) * outcomes[order] / (1 - propensity)
        - treatment[order] * outcomes[order] / propensity
    )

    return np.r_[0, np.cumsum(incremental_retention)]


uplift_fraction = np.linspace(0, 1, len(X_test) + 1)
qini_results = {}

plt.figure(figsize=(10, 6))

for name, scores in uplift_scores.items():
    gain = qini_curve(scores, uplift_y_test, T_test)
    random_gain = uplift_fraction * gain[-1]

    qini_results[name] = np.trapezoid(
        (gain - random_gain) / len(X_test),
        uplift_fraction
    )

    plt.plot(uplift_fraction * 100, gain, label=name)

plt.plot(
    uplift_fraction * 100, random_gain,
    "--", color="gray", label="Random targeting"
)

plt.xlabel("Customers targeted (%)")
plt.ylabel("Estimated incremental customers retained")
plt.title("Qini Curve: Uplift vs. Churn-Risk Targeting")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print("Qini coefficients:")
print(pd.Series(qini_results).round(4))


# Targeting performance against recorded true uplift
all_uplift_scores = {
    **uplift_scores,
    "Oracle": tau_test
}

plt.figure(figsize=(10, 6))

for name, scores in all_uplift_scores.items():
    order = uplift_rank(scores)
    true_gain = np.r_[0, np.cumsum(tau_test[order])]

    plt.plot(
        uplift_fraction * 100,
        true_gain,
        label=name
    )

plt.plot(
    uplift_fraction * 100,
    uplift_fraction * tau_test.sum(),
    "--", color="gray", label="Random targeting"
)

plt.xlabel("Customers targeted (%)")
plt.ylabel("True expected incremental customers retained")
plt.title("Targeting Performance Against Known True Uplift")
plt.legend()
plt.grid(alpha=0.3)
plt.show()


# Compare targeting depths
uplift_rows = []

for depth in [0.10, 0.20, 0.30, 0.50]:
    k = max(1, int(len(X_test) * depth))

    risk_gain = tau_test[uplift_rank(risk_scores)[:k]].sum()

    for name, scores in all_uplift_scores.items():
        selected = uplift_rank(scores)[:k]
        expected_retained = tau_test[selected].sum()

        uplift_rows.append({
            "Depth": f"{depth:.0%}",
            "Method": name,
            "Customers targeted": k,
            "Expected customers retained": expected_retained,
            "Average true uplift": tau_test[selected].mean(),
            "Additional saves vs risk": expected_retained - risk_gain,
            "Improvement vs risk (%)": (
                100 * (expected_retained - risk_gain) / risk_gain
                if risk_gain > 0 else np.nan
            )
        })

    uplift_rows.append({
        "Depth": f"{depth:.0%}",
        "Method": "Random targeting",
        "Customers targeted": k,
        "Expected customers retained": k * tau_test.mean(),
        "Average true uplift": tau_test.mean(),
        "Additional saves vs risk": k * tau_test.mean() - risk_gain,
        "Improvement vs risk (%)": (
            100 * (k * tau_test.mean() - risk_gain) / risk_gain
            if risk_gain > 0 else np.nan
        )
    })

uplift_targeting_results = pd.DataFrame(uplift_rows)

print("\nTargeting Performance")
display(uplift_targeting_results.round(4))


# Evaluate recovery of true heterogeneity
def uplift_correlation(predicted, actual):
    if np.std(predicted) < 1e-12 or np.std(actual) < 1e-12:
        return np.nan
    return np.corrcoef(predicted, actual)[0, 1]


# Constant treatment effect estimated from the training experiment
constant_effect = (
    uplift_y_train[T_train == 0].mean()
    - uplift_y_train[T_train == 1].mean()
)

constant_predictions = np.full(len(tau_test), constant_effect)

uplift_evaluation_rows = []

for name, predictions in {
    "T-learner": uplift_t,
    "S-learner": uplift_s,
    "Constant-effect benchmark": constant_predictions,
    "Oracle constant benchmark": np.full(len(tau_test), tau_test.mean())
}.items():

    uplift_evaluation_rows.append({
        "Method": name,
        "Mean predicted uplift": predictions.mean(),
        "Predicted uplift SD": predictions.std(),
        "Correlation with truth": uplift_correlation(predictions, tau_test),
        "PEHE (RMSE)": np.sqrt(
            mean_squared_error(tau_test, predictions)
        )
    })

uplift_evaluation = pd.DataFrame(uplift_evaluation_rows)

print("\nTreatment Effect Recovery")
display(uplift_evaluation.round(4))

print(f"Mean true uplift: {tau_test.mean():.4f}")
print(f"True uplift SD: {tau_test.std():.4f}")
print(
    f"Correlation between churn risk and true uplift: "
    f"{uplift_correlation(risk_scores, tau_test):.4f}"
)


# Compare estimated and true uplift by customer segment
uplift_segment_results = pd.DataFrame({
    "Segment": df.loc[X_test.index, "segment"].to_numpy(),
    "True uplift": tau_test,
    "T-learner": uplift_t,
    "S-learner": uplift_s,
    "Churn risk": risk_scores
}).groupby("Segment").mean()

print("\nUplift by Customer Segment")
display(uplift_segment_results.round(4))

uplift_segment_results[
    ["True uplift", "T-learner", "S-learner"]
].plot(kind="bar", figsize=(10, 5))

plt.ylabel("Reduction in churn probability")
plt.title("Estimated vs. True Uplift by Segment")
plt.xticks(rotation=0)
plt.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.show()
```

**Changes I made:**

The first AI response assumed that my data was stored in NumPy arrays and did not account for categorical variables or missing values. I revised the prompt to explain my notebook's actual data structure and asked the model to incorporate the existing preprocessing pipeline, randomized treatment assignments, and recorded true uplift. The second response addressed those issues. However, I still had to change the references from `X_train` and `X_test` to `X_train_raw` and `X_test_raw` to match my notebook's variable names. After making that correction, the code ran successfully.

The final results showed that the S-learner recovered the true treatment-effect heterogeneity more accurately than the T-learner, with correlations of 0.953 and 0.907, respectively. Both substantially outperformed churn-risk targeting, generating 38.4 expected incremental retentions among the top 10% of customers, compared with 4.8 under risk targeting.
