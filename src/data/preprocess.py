import os
import pandas as pd
from .load_data import load_dataset


def clean_dataset(df):
    """Clean the train or test data. Works on both because it never drops rows."""
    df = df.copy()  # Copies so we don't change original df

    # Customer Status is useless because all inactive people have churned in train set, and everyone is active in the test set
    df = df.drop(columns=['Customer Status'])

    # Support Calls: replaces 'none' with 0 calls and missing values are unknown and get a -1
    df['Support Calls'] = df['Support Calls'].replace('none', '0') 
    df['Support Calls'] = pd.to_numeric(df['Support Calls']) # Converts off a string to number
    df['Support Calls'] = df['Support Calls'].fillna(-1)

    # Payment Delay: rebuilt to find delay between payment date and due date
    due = pd.to_datetime(df['Last Due Date'], format='%m-%d')
    paid = pd.to_datetime(df['Last Payment Date'], format='%m-%d')
    df['Payment Delay'] = (paid - due).dt.days

    # Tenure and Last Interaction: missing values become -1
    df['Tenure'] = df['Tenure'].fillna(-1)
    df['Last Interaction'] = df['Last Interaction'].fillna(-1)

    return df


if __name__ == "__main__":
    train_raw = load_dataset("data/raw/train.csv")
    test_raw = load_dataset("data/raw/test.csv")

    train_clean = clean_dataset(train_raw)
    test_clean = clean_dataset(test_raw)

    os.makedirs("data/processed", exist_ok=True)
    train_clean.to_csv("data/processed/train_clean.csv", index=False) # Writes cleaned file named "train_clean" to processed data section
    test_clean.to_csv("data/processed/test_clean.csv", index=False) # Writes cleaned file named "test_clean" to processed data section

    print("Cleaned train set:", train_clean.shape)
    print("Cleaned test set:", test_clean.shape)
    print("Missing values left in train:", train_clean.isnull().sum().sum()) # First sum() counts missing values per column, second sum() adds those into one total