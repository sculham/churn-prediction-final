from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score


def train_knn_model(X_train, y_train, k=75):
    """Scale the features, then trains a k-NN classifier."""
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k, algorithm='brute', n_jobs=-1)
    )
    model.fit(X_train, y_train)
    return model


def tune_knn(X_train, y_train, X_val, y_val, k_values=(25, 51, 75, 101, 125, 151, 175)): # Had Claude help write this function definition to ensure it properly output in main.py
    """Try several values of k and return the one with the best validation AUC."""
    aucs = []
    for k in k_values:
        model = train_knn_model(X_train, y_train, k)
        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        aucs.append(auc)
        print("k =", k, " validation AUC =", round(auc, 4))
    return k_values[aucs.index(max(aucs))]


if __name__ == "__main__":
    from src.utils.helper_functions import get_data # Had help from Claude here on how to use the helper_function

    X_train, X_val, y_train, y_val, X_test = get_data()
    model = train_knn_model(X_train, y_train)
    print("k-NN (k=75) validation AUC:", roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))