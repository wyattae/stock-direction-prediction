FEATURE_COLUMNS = [
    "Daily_Return",
    "MA_5",
    "MA_20",
    "Volatility_5"
]


def engineer_features(df):
    df = df.copy()

    # Calculate daily returns
    df["Daily_Return"] = df["Close"].pct_change()

    # Calculate relative moving averages
    df["MA_5"] = df["Close"].rolling(5).mean() / df["Close"] - 1
    df["MA_20"] = df["Close"].rolling(20).mean() / df["Close"] - 1

    # Calculate rolling volatility
    df["Volatility_5"] = df["Daily_Return"].rolling(5).std()

    return df


def create_target(df):
    df = df.copy()

    # Binary target: next trading day closes higher
    df["Next_Close"] = df["Close"].shift(-1)
    df["Target"] = (df["Next_Close"] > df["Close"]).astype(int)

    return df


def prepare_model_data(df):
    df = engineer_features(df)
    df = create_target(df)

    # Remove incomplete observations
    df = df.dropna(
        subset=FEATURE_COLUMNS + ["Next_Close"]
    ).reset_index(drop=True)

    X = df[FEATURE_COLUMNS]
    y = df["Target"]

    return X, y