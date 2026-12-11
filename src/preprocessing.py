import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(file_path):
    return pd.read_csv(file_path)


def preprocess_data(df):
    df = df.copy()

    # Convert Date to datetime
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort chronologically
    df = df.sort_values("Date").reset_index(drop=True)

    # Remove unused column
    df = df.drop(columns=["OpenInt"])

    # Correct zero-volume records
    df["Volume"] = df["Volume"].replace(0, float("nan"))
    df["Volume"] = df["Volume"].ffill()

    return df


def split_data(X, y, test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        shuffle=False
    )

    # Prevent training targets from crossing
    # the testing boundary
    X_train = X_train.iloc[:-1]
    y_train = y_train.iloc[:-1]

    return X_train, X_test, y_train, y_test