import pandas as pd
from sklearn import metrics


def evaluate_model(model_name, y_true, y_pred, y_prob):
    """Return a dictionary of metrics for one model."""
    cm = metrics.confusion_matrix(y_true, y_pred)
    tn = cm[0, 0]
    fp = cm[0, 1]
    fn = cm[1, 0]
    tp = cm[1, 1]

    results = {
        'Model': model_name,
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
        'Accuracy': (tp + tn) / (tp + tn + fp + fn),
        'Precision': tp / (tp + fp),
        'Recall': tp / (tp + fn),
        'Specificity': tn / (tn + fp),
        'F1': metrics.f1_score(y_true, y_pred),
        'AUC': metrics.roc_auc_score(y_true, y_prob),
    }
    return results


def make_results_table(results_list):
    """Put the results from all the models into one table."""
    return pd.DataFrame(results_list)