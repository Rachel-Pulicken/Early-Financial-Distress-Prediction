
import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.callbacks import EarlyStopping

from src.model import build_model


def train_model(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test
):

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Build LSTM model
    model = build_model(
        X_train.shape[1],
        X_train.shape[2]
    )

    print("\nLSTM Model Architecture:")
    model.summary()

    # Handle class imbalance
    classes = np.unique(y_train)

    if len(classes) < 2:
        raise ValueError(
            "Training data must contain both distress classes."
        )

    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train.astype(int)
    )

    class_weights = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }

    # Stop training when validation loss stops improving
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True
    )

    # Train model
    history = model.fit(

        X_train,
        y_train,

        epochs=50,

        batch_size=32,

        validation_data=(X_val, y_val),

        callbacks=[early_stop],

        class_weight=class_weights,

        verbose=1
    )

    # Save trained model
    model.save(
        "models/financial_distress_lstm_model.keras"
    )

    print("\nModel training completed!")

    # Test predictions
    probabilities = model.predict(X_test).flatten()

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # Evaluation metrics
    print("\nMODEL EVALUATION")

    print(
        "Accuracy:",
        accuracy_score(y_test, predictions)
    )

    print(
        "Precision:",
        precision_score(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print(
        "Recall:",
        recall_score(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print(
        "F1 Score:",
        f1_score(
            y_test,
            predictions,
            zero_division=0
        )
    )

    if len(np.unique(y_test)) == 2:
        print(
            "ROC-AUC:",
            roc_auc_score(y_test, probabilities)
        )
    else:
        print("ROC-AUC cannot be calculated: test set has one class.")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    print("\nConfusion Matrix:")
    print(cm)

    # Save confusion matrix graph
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['No Distress', 'Distress']
    )

    display.plot()
    plt.title("Confusion Matrix")
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    # Accuracy graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history['accuracy'],
        label='Training Accuracy'
    )

    plt.plot(
        history.history['val_accuracy'],
        label='Validation Accuracy'
    )

    plt.title("LSTM Model Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.savefig("outputs/accuracy.png")
    plt.close()

    # Loss graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history['loss'],
        label='Training Loss'
    )

    plt.plot(
        history.history['val_loss'],
        label='Validation Loss'
    )

    plt.title("LSTM Model Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    plt.savefig("outputs/loss.png")
    plt.close()

    print("\nEvaluation graphs saved!")

    return model, probabilities, predictions
