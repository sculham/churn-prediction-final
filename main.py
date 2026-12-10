from src.data.load_data import load_train_test
from src.data.preprocess import clean_dataset
from src.features.build_features import build_features
from src.data.split_data import split_dataset
from src.models.rule_model import rule_prob, rule_predict
from src.models.knn_model import train_knn_model, tune_knn
from src.models.tree_model import train_tree_model, tune_tree
from src.models.model_train import evaluate_model, make_results_table
from src.visualization.performance import plot_confusion_matrices, plot_roc_curves

# Used Claude to ensure it looked as much like your example as possible
# Tuning takes several minutes. Set this to True to re-run it.
# The best values found earlier were k = 75 and max_depth = 8.
RUN_TUNING = False


def main():
    print("---Loading data...")
    train_raw, test_raw = load_train_test()
    print("Train:", train_raw.shape, " Test:", test_raw.shape)

    print("---Cleaning data...")
    train_clean = clean_dataset(train_raw)
    test_clean = clean_dataset(test_raw)

    print("---Building features...")
    X, y, X_test = build_features(train_clean, test_clean)

    print("---Splitting data (70/30)...")
    X_train, X_val, y_train, y_val = split_dataset(X, y)
    print("Training size:", X_train.shape, " Validation size:", X_val.shape)

    best_k = 75
    best_depth = 8
    if RUN_TUNING: # Assistance from Claude here
        print("---Tuning k for k-NN...")
        best_k = tune_knn(X_train, y_train, X_val, y_val)
        print("Best k:", best_k)
        print("---Tuning depth for decision tree...")
        best_depth = tune_tree(X_train, y_train, X_val, y_val)
        print("Best depth:", best_depth)

    print("---Training models...")
    knn_model = train_knn_model(X_train, y_train, k=best_k)
    tree_model = train_tree_model(X_train, y_train, max_depth=best_depth)

    print("---Evaluating on validation set...")
    predictions = {
        'Rule-based': rule_predict(X_val),
        'k-NN (k=' + str(best_k) + ')': knn_model.predict(X_val),
        'Decision Tree (depth=' + str(best_depth) + ')': tree_model.predict(X_val),
    }
    probabilities = {
        'Rule-based': rule_prob(X_val),
        'k-NN (k=' + str(best_k) + ')': knn_model.predict_proba(X_val)[:, 1],
        'Decision Tree (depth=' + str(best_depth) + ')': tree_model.predict_proba(X_val)[:, 1],
    }

    results = []
    for name in predictions:
        results.append(evaluate_model(name, y_val, predictions[name], probabilities[name]))
    print(make_results_table(results).to_string())

    print("---Making plots (close each window to continue)...")
    plot_confusion_matrices(y_val, predictions)
    plot_roc_curves(y_val, probabilities)

    print("Done.")


if __name__ == "__main__":
    main()