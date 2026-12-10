import pandas as pd

# The columns the models use (Customer Status is left out on purpose)
l_of_features = ['Age', 'Gender', 'Usage Frequency', 'Subscription Type', 'Contract Length',
            'Total Spend', 'Support Calls', 'Payment Delay', 'Last Interaction', 'Tenure']


def build_features(train_clean, test_clean):
    """Turn the cleaned train and test data into model-ready X, y, and X_test."""
    # get_dummies turns text columns into 0/1 columns the models can use
    X = pd.get_dummies(train_clean[l_of_features], dtype=int) # Idea to use get_dummies was given to me by Claude
    y = train_clean['Churn']

    # Build the test data the same way, then force the same columns in the same order as train
    X_test = pd.get_dummies(test_clean[l_of_features], dtype=int)
    X_test = X_test.reindex(columns=X.columns, fill_value=0)

    return X, y, X_test


if __name__ == "__main__":
    from src.data.load_data import load_train_test
    from src.data.preprocess import clean_dataset

    train_raw, test_raw = load_train_test()
    X, y, X_test = build_features(clean_dataset(train_raw), clean_dataset(test_raw))

    print("X's shape:", X.shape, " y's shape:", y.shape, " X_test shape:", X_test.shape)