import pandas as pd

def load_dataset(file_path):
    """Load in a CSV file and return it as a DataFrame."""
    return pd.read_csv(file_path)

def load_train_test():
    """Load the Kaggle train and test files from raw data."""
    train_raw = pd.read_csv('data/raw/train.csv')
    test_raw = pd.read_csv('data/raw/test.csv')
    return train_raw, test_raw

if __name__ == "__main__":
    train_raw, test_raw = load_train_test()
    print('train:', train_raw.shape, ' test:', test_raw.shape)