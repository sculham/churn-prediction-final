from sklearn.model_selection import train_test_split


def split_dataset(X, y, val_size=0.3, seed=123):
    """Split X and y into a 70% training set and a 30% validation set."""
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=seed
    )
    return X_train, X_val, y_train, y_val


if __name__ == "__main__":
    from src.data.load_data import load_train_test
    from src.data.preprocess import clean_dataset
    from src.features.build_features import build_features

    train_raw, test_raw = load_train_test()
    X, y, X_test = build_features(clean_dataset(train_raw), clean_dataset(test_raw))

    X_train, X_val, y_train, y_val = split_dataset(X, y)
    print("Training size:", X_train.shape)
    print("Validation size:", X_val.shape)