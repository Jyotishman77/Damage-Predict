import pickle
import pandas as pd

# ---------------------------------------------------
# Load trained XGBoost model
# ---------------------------------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------------------------------------------
# Extract feature names used during training
# ---------------------------------------------------
TRAINING_COLUMNS = model.get_booster().feature_names


# ---------------------------------------------------
# Preprocessing function
# ---------------------------------------------------
def preprocess_input(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts raw user input into model-ready format
    - One-hot encodes categorical variables
    - Aligns columns with training features
    """

    # One-hot encode categorical variables
    df_encoded = pd.get_dummies(df)

    # Add missing columns (present during training but absent in input)
    for col in TRAINING_COLUMNS:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    # Remove extra columns (present in input but not used during training)
    df_encoded = df_encoded[TRAINING_COLUMNS]

    return df_encoded


# ---------------------------------------------------
# Prediction function
# ---------------------------------------------------
def predict_damage(df: pd.DataFrame):
    """
    Predict earthquake damage class
    Input: raw dataframe
    Output: prediction array
    """

    df_processed = preprocess_input(df)

    predictions = model.predict(df_processed)

    return predictions


# ---------------------------------------------------
# Human-readable labels (optional)
# ---------------------------------------------------
DAMAGE_LABELS = {
    0: "Safe",
    1: "Moderate Damage",
    2: "Severe Damage"
}


def predict_damage_label(df: pd.DataFrame):
    """
    Returns damage category labels
    """

    preds = predict_damage(df)

    return [DAMAGE_LABELS[int(p)] for p in preds]

