
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib
import os

FEATURES = [
    'revenue',
    'operating_expense',
    'cash_flow',
    'receivables',
    'payables',
    'debt'
]


def load_and_preprocess():

    # Load dataset
    df = pd.read_csv("dataset/financial_data.csv")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Convert period into datetime
    df['period'] = pd.to_datetime(df['period'])

    # Sort records by business and period
    df = df.sort_values(
        ['business_id', 'period']
    ).reset_index(drop=True)

    # Split businesses: 70% training, 15% validation,
    # 15% testing
    splitter1 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.30,
        random_state=42
    )

    train_idx, remaining_idx = next(
        splitter1.split(df, groups=df['business_id'])
    )

    train_df = df.iloc[train_idx].copy()
    remaining_df = df.iloc[remaining_idx].copy()

    splitter2 = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    val_idx, test_idx = next(
        splitter2.split(
            remaining_df,
            groups=remaining_df['business_id']
        )
    )

    val_df = remaining_df.iloc[val_idx].copy()
    test_df = remaining_df.iloc[test_idx].copy()

    # Handle missing values
    imputer = SimpleImputer(strategy='median')

    train_df[FEATURES] = imputer.fit_transform(
        train_df[FEATURES]
    )

    val_df[FEATURES] = imputer.transform(
        val_df[FEATURES]
    )

    test_df[FEATURES] = imputer.transform(
        test_df[FEATURES]
    )

    # Normalise financial features
    scaler = StandardScaler()

    train_df[FEATURES] = scaler.fit_transform(
        train_df[FEATURES]
    )

    val_df[FEATURES] = scaler.transform(
        val_df[FEATURES]
    )

    test_df[FEATURES] = scaler.transform(
        test_df[FEATURES]
    )

    # Save preprocessing objects
    os.makedirs("models", exist_ok=True)

    joblib.dump(imputer, "models/imputer.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("\nPreprocessing completed!")

    print("Training businesses:",
          train_df['business_id'].nunique())

    print("Validation businesses:",
          val_df['business_id'].nunique())

    print("Testing businesses:",
          test_df['business_id'].nunique())

    return train_df, val_df, test_df
