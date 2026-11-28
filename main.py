
from src.data_preprocessing import load_and_preprocess

from src.sequence_generation import prepare_all_sequences

from src.train import train_model

from src.prediction import save_predictions


def main():

    print("=" * 55)
    print("EARLY FINANCIAL DISTRESS PREDICTION SYSTEM")
    print("=" * 55)

    # STEP 1: Data preprocessing
    print("\nSTEP 1: DATA PREPROCESSING")

    train_df, val_df, test_df = load_and_preprocess()

    # STEP 2: Sequence generation
    print("\nSTEP 2: SEQUENCE GENERATION")

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        test_metadata
    ) = prepare_all_sequences(
        train_df,
        val_df,
        test_df
    )

    # STEP 3: Model training and evaluation
    print("\nSTEP 3: MODEL TRAINING AND EVALUATION")

    model, probabilities, predictions = train_model(
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    )

    # STEP 4: Financial risk prediction
    print("\nSTEP 4: RISK PREDICTION")

    results = save_predictions(
        probabilities,
        predictions,
        y_test,
        test_metadata
    )

    print("\n" + "=" * 55)
    print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 55)

    print("\nGenerated Files:")
    print("1. Trained LSTM Model")
    print("2. Financial Distress Predictions")
    print("3. Accuracy Graph")
    print("4. Loss Graph")
    print("5. Confusion Matrix")


if __name__ == "__main__":
    main()
