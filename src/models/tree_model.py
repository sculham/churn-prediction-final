from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score


def train_tree_model(X_train, y_train, max_depth=8, seed=123):
    """Train a decision tree with a fixed seed so results repeat."""
    model = DecisionTreeClassifier(criterion='entropy', max_depth=max_depth, random_state=seed)
    model.fit(X_train, y_train)
    return model


def tune_tree(X_train, y_train, X_val, y_val, depths=range(1, 16)):
    """Try several tree depths and return the one with the best validation AUC."""
    aucs = []
    for depth in depths:
        model = train_tree_model(X_train, y_train, max_depth=depth)
        auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
        aucs.append(auc)
        print("depth =", depth, " validation AUC =", round(auc, 4))
    return list(depths)[aucs.index(max(aucs))]


if __name__ == "__main__":
    from src.utils.helper_functions import get_data

    X_train, X_val, y_train, y_val, X_test = get_data()
    model = train_tree_model(X_train, y_train)
    print("Decision tree (depth=8) validation AUC:", roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))