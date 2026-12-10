def rule_prob(d):
    """Score from 0 to 1: the fraction of the 3 churn rules a customer breaks."""
    broken = (
        (d['Support Calls'] >= 5).astype(int)       # 5+ support calls
        + (d['Payment Delay'] >= 21).astype(int)    # paid 21+ days late
        + (d['Last Interaction'] >= 16).astype(int) # 16+ days since last interaction
    )
    return (broken / 3).values  # 0, 0.33, 0.67, or 1


def rule_predict(d):
    """Predict churn (1) if the customer breaks ANY rule, otherwise 0."""
    pred_churn = (d['Support Calls'] >= 5) | (d['Payment Delay'] >= 21) | (d['Last Interaction'] >= 16)
    return pred_churn.astype(int).values


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    from src.utils.helper_functions import get_data

    X_train, X_val, y_train, y_val, X_test = get_data()
    print("Rule-based validation AUC:", roc_auc_score(y_val, rule_prob(X_val)))