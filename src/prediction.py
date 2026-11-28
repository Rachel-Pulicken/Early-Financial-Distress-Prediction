
import pandas as pd
import os


def categorize_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Moderate Risk"

    else:
        return "High Risk"


def save_predictions(
    probabilities,
    predictions,
    actual_values,
    metadata
):

    os.makedirs("outputs", exist_ok=True)

    risk_categories = [
        categorize_risk(p)
        for p in probabilities
    ]

    results = pd.DataFrame(metadata)

    results['actual_distress'] = actual_values

    results['predicted_distress'] = predictions

    results['distress_probability'] = probabilities

    results['risk_category'] = risk_categories

    # Save prediction results
    results.to_csv(
        "outputs/financial_distress_predictions.csv",
        index=False
    )

    print("\nFINANCIAL DISTRESS PREDICTIONS")

    print(results.head(20).to_string(index=False))

    print("\nRisk Category Distribution:")

    print(
        results['risk_category'].value_counts()
    )

    print("\nPredictions saved successfully!")

    return results
