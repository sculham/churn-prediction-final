from src.data.load_data import load_train_test
from src.data.preprocess import clean_dataset
from src.features.build_features import build_features
from src.data.split_data import split_dataset


def get_data():
    """Run load, clean, features and split. Returns everything the models need."""
    train_raw, test_raw = load_train_test()
    X, y, X_test = build_features(clean_dataset(train_raw), clean_dataset(test_raw))
    X_train, X_val, y_train, y_val = split_dataset(X, y)
    return X_train, X_val, y_train, y_val, X_test