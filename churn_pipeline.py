
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    brier_score_loss, log_loss
)
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError


def build_pipeline() -> Pipeline:
    """Create an unfitted churn prediction pipeline."""
    num_cols = [
        "tenure_months", "monthly_usage", "support_tickets",
        "late_payments", "monthly_fee"
    ]
    cat_cols = ["segment", "region"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(C=0.1, max_iter=2000))
    ])


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    """Evaluate predictions and probability calibration."""
    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)

    return {
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "roc_auc": roc_auc_score(y, probs),
        "average_precision": average_precision_score(y, probs),
        "brier_score": brier_score_loss(y, probs),
        "log_loss": log_loss(y, probs)
    }


def targeting_value(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cost: float,
    depth: float,
    save_rate: float
) -> float:
    """Estimate net retained revenue under an assumed save rate."""
    assert 0 < depth <= 1
    assert 0 <= save_rate <= 1

    probs = model.predict_proba(X)[:, 1]
    n = max(1, int(len(X) * depth))
    selected = np.argsort(probs)[::-1][:n]

    annual_revenue = X["monthly_fee"].to_numpy()[selected] * 12
    saved_revenue = np.sum(probs[selected] * save_rate * annual_revenue)

    return float(saved_revenue - n * cost)


def check_leakage():
    """Verify the pipeline is unfitted and preprocessing uses training data only."""
    model = build_pipeline()

    try:
        check_is_fitted(model.named_steps["preprocessor"])
        raise AssertionError("Preprocessing was fitted before the split")
    except NotFittedError:
        pass

    data = pd.DataFrame({
        "tenure_months": [1, 2, 3, 4, 1000, 2000],
        "monthly_usage": [10, 20, 30, 40, 500, 600],
        "support_tickets": [0, 1, 2, 1, 3, 4],
        "late_payments": [0, 1, 0, 1, 2, 3],
        "monthly_fee": [20, 35, 50, 75, 20, 75],
        "segment": ["Low risk", "Medium risk", "High risk",
                    "Low risk", "Medium risk", "High risk"],
        "region": ["North", "South", "East", "West", "North", "South"]
    })

    train = data.iloc[:4]
    test = data.iloc[4:]

    processor = model.named_steps["preprocessor"]
    processor.fit(train)

    fitted_median = processor.named_transformers_[
        "num"
    ].named_steps["imputer"].statistics_[0]

    assert fitted_median == train["tenure_months"].median()
    assert fitted_median != data["tenure_months"].median()

    return True


if __name__ == "__main__":
    assert check_leakage()
    print("Leakage test passed")
    print("Churn pipeline module ready")
