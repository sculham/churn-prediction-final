import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import metrics


def plot_confusion_matrices(y_true, predictions):
    """Draw one confusion matrix for each model. predictions is a dictionary: model name -> 0/1 predictions."""
    fig, axes = plt.subplots(1, len(predictions), figsize=(5 * len(predictions), 4)) # Claude was very useful for help me develop the subplots and how to size them

    for ax, (name, pred) in zip(axes, predictions.items()): # Use Claude to help me govern this for loop with the loop control variable
        cm = metrics.confusion_matrix(y_true, pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_title(name)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    plt.tight_layout() # Used Claude to help me make it look better
    plt.show()


def plot_roc_curves(y_true, probabilities):
    """Draw all ROC curves on one plot. probabilities is a dictionary: model name -> churn probabilities."""
    plt.figure(figsize=(7, 6)) # Hard coded in to make it look best

    for name, prob in probabilities.items():
        fpr, tpr, not_needed = metrics.roc_curve(y_true, prob) # Returns FPR, TPR, and thresholds which isn't needed
        auc = round(metrics.roc_auc_score(y_true, prob), 4)
        plt.plot(fpr, tpr, label=name + ' = ' + str(auc))

    plt.plot([0, 1], [0, 1], '--', label='Random guessing', color='black')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curves according to validation set')
    plt.legend(loc='lower right')
    plt.show()


if __name__ == "__main__":
    from src.utils.helper_functions import get_data
    from src.models.rule_model import rule_prob, rule_predict
    from src.models.knn_model import train_knn_model
    from src.models.tree_model import train_tree_model
    from src.models.model_train import evaluate_model, make_results_table

    X_train, X_val, y_train, y_val, X_test = get_data()

    knn_model = train_knn_model(X_train, y_train)
    tree_model = train_tree_model(X_train, y_train)

    predictions = {
        'Rule-based': rule_predict(X_val),
        'k-NN (k=75)': knn_model.predict(X_val),
        'Decision Tree (depth=8)': tree_model.predict(X_val),
    }
    probabilities = {
        'Rule-based': rule_prob(X_val),
        'k-NN (k=75)': knn_model.predict_proba(X_val)[:, 1],
        'Decision Tree (depth=8)': tree_model.predict_proba(X_val)[:, 1],
    }

    # One results table with all three models
    results = [evaluate_model(name, y_val, predictions[name], probabilities[name]) for name in predictions] # Kept messing up subsetting and list comprehension here so I used Claude to make it run smoother
    print(make_results_table(results).to_string()) # Help from Claude on best way to "results"

    plot_confusion_matrices(y_val, predictions)
    plot_roc_curves(y_val, probabilities)