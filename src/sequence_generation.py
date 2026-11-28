
import numpy as np
from src.data_preprocessing import FEATURES

TIME_STEPS = 6


def create_sequences(data):

    X = []
    y = []
    metadata = []

    for business_id, group in data.groupby('business_id'):

        group = group.sort_values('period')

        values = group[FEATURES].values
        targets = group['distress'].values

        # Generate six-month sequences
        for i in range(TIME_STEPS, len(group)):

            X.append(
                values[i - TIME_STEPS:i]
            )

            # Predict distress in the next month
            y.append(targets[i])

            metadata.append({
                'business_id': business_id,
                'prediction_period': group.iloc[i]['period']
            })

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        metadata
    )


def prepare_all_sequences(train_df, val_df, test_df):

    X_train, y_train, _ = create_sequences(train_df)

    X_val, y_val, _ = create_sequences(val_df)

    X_test, y_test, test_metadata = create_sequences(test_df)

    print("\nSequence Generation Completed!")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    if not all(len(x) > 0 for x in [X_train, X_val, X_test]):
        raise ValueError(
            "Not enough records to generate sequences."
        )

    return (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        test_metadata
    )
