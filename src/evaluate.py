from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

def evaluate_binary(y_true, y_proba, threshold: float) -> dict:
    """Compute standard metrics for imbalanced binary classification."""
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "threshold": float(threshold),
        "classification_report": classification_report(y_true, y_pred, digits=3, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }
