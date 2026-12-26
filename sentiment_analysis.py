
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "1429_1.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

MODEL_FILE = MODEL_DIR / "sentiment_model.joblib"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD DATASET
# ==================================================

def load_dataset():

    print("\n[1/7] Loading dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Place 1429_1.csv inside the data folder."
        )

    required_columns = [
        "reviews.text",
        "reviews.rating"
    ]

    try:
        df = pd.read_csv(
            DATA_FILE,
            usecols=required_columns,
            low_memory=False
        )

    except UnicodeDecodeError:
        df = pd.read_csv(
            DATA_FILE,
            usecols=required_columns,
            low_memory=False,
            encoding="latin-1"
        )

    print(f"Original dataset rows: {len(df):,}")

    return df


# ==================================================
# 3. DATA CLEANING AND SENTIMENT LABELING
# ==================================================

def clean_dataset(df):

    print("\n[2/7] Cleaning dataset...")

    df = df.dropna(
        subset=["reviews.text", "reviews.rating"]
    ).copy()

    df["reviews.text"] = (
        df["reviews.text"]
        .astype(str)
        .str.strip()
    )

    df["reviews.rating"] = pd.to_numeric(
        df["reviews.rating"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["reviews.rating"]
    )

    df = df[
        df["reviews.text"].str.len() > 0
    ]

    # Keep only ratings 1, 2, 4 and 5.
    # Rating 3 is excluded as neutral.

    df = df[
        df["reviews.rating"].isin([1, 2, 4, 5])
    ].copy()

    # Create sentiment labels.

    df["sentiment"] = np.where(
        df["reviews.rating"] >= 4,
        "Positive",
        "Negative"
    )

    # Remove duplicate review-rating combinations.

    df = df.drop_duplicates(
        subset=["reviews.text", "reviews.rating"]
    )

    df = df.rename(
        columns={"reviews.text": "review"}
    )

    print(f"Cleaned dataset rows: {len(df):,}")

    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    if df["sentiment"].nunique() != 2:
        raise ValueError(
            "Both Positive and Negative reviews are required."
        )

    if df["sentiment"].value_counts().min() < 3:
        raise ValueError(
            "Not enough samples in one sentiment class."
        )

    return df


# ==================================================
# 4. SPLIT DATASET
# ==================================================

def split_dataset(df):

    print("\n[3/7] Splitting dataset...")

    X = df["review"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"Training samples: {len(X_train):,}")
    print(f"Testing samples: {len(X_test):,}")

    return X_train, X_test, y_train, y_test


# ==================================================
# 5. CREATE MACHINE LEARNING PIPELINE
# ==================================================

def create_model():

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=30000,
                min_df=2,
                sublinear_tf=True
            )
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    return model


# ==================================================
# 6. TRAIN AND TUNE DECISION THRESHOLD
# ==================================================

def train_model(X_train, y_train):

    print("\n[4/7] Training and tuning model...")

    # Split training data into fitting and validation sets.

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=42,
        stratify=y_train
    )

    model = create_model()

    # Train initial model.

    print("Training initial model...")

    model.fit(X_fit, y_fit)

    # Obtain Positive class probabilities.

    positive_index = list(
        model.classes_
    ).index("Positive")

    val_probabilities = model.predict_proba(
        X_val
    )[:, positive_index]

    # Find threshold that maximizes macro F1.

    best_threshold = 0.50
    best_macro_f1 = -1

    print("Searching for the best decision threshold...")

    for threshold in np.arange(0.30, 0.81, 0.01):

        val_predictions = np.where(
            val_probabilities >= threshold,
            "Positive",
            "Negative"
        )

        score = f1_score(
            y_val,
            val_predictions,
            average="macro",
            zero_division=0
        )

        if score > best_macro_f1:
            best_macro_f1 = score
            best_threshold = float(threshold)

    print(f"\nBest threshold: {best_threshold:.2f}")
    print(f"Validation macro F1: {best_macro_f1:.4f}")

    # Retrain using all training data.

    print("\nRetraining using complete training dataset...")

    model.fit(X_train, y_train)

    print("Final model training completed!")

    return model, best_threshold


# ==================================================
# 7. EVALUATE MODEL
# ==================================================

def evaluate_model(model, X_test, y_test, threshold):

    print("\n[5/7] Evaluating final model...")

    positive_index = list(
        model.classes_
    ).index("Positive")

    probabilities = model.predict_proba(
        X_test
    )[:, positive_index]

    predictions = np.where(
        probabilities >= threshold,
        "Positive",
        "Negative"
    )

    # Calculate performance metrics.

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    positive_precision = precision_score(
        y_test,
        predictions,
        pos_label="Positive",
        zero_division=0
    )

    positive_recall = recall_score(
        y_test,
        predictions,
        pos_label="Positive",
        zero_division=0
    )

    positive_f1 = f1_score(
        y_test,
        predictions,
        pos_label="Positive",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    # Detailed report.

    report = classification_report(
        y_test,
        predictions,
        labels=["Negative", "Positive"],
        zero_division=0
    )

    print("\n" + "=" * 50)
    print("FINAL MODEL PERFORMANCE")
    print("=" * 50)

    print(f"Threshold:          {threshold:.2f}")
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"Positive Precision: {positive_precision:.4f}")
    print(f"Positive Recall:    {positive_recall:.4f}")
    print(f"Positive F1-score:  {positive_f1:.4f}")
    print(f"Macro F1-score:     {macro_f1:.4f}")

    print("\nClassification Report:")
    print(report)

    # Save evaluation results.

    results_file = OUTPUT_DIR / "model_evaluation.txt"

    with open(
        results_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "AMAZON REVIEW SENTIMENT ANALYSIS - TUNED MODEL\n"
        )

        file.write("=" * 50 + "\n\n")

        file.write(
            f"Decision Threshold: {threshold:.2f}\n"
        )

        file.write(
            f"Accuracy: {accuracy:.4f}\n"
        )

        file.write(
            f"Positive Precision: {positive_precision:.4f}\n"
        )

        file.write(
            f"Positive Recall: {positive_recall:.4f}\n"
        )

        file.write(
            f"Positive F1-score: {positive_f1:.4f}\n"
        )

        file.write(
            f"Macro F1-score: {macro_f1:.4f}\n\n"
        )

        file.write("Classification Report:\n")
        file.write(report)

    # Generate confusion matrix.

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["Negative", "Positive"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title(
        "Amazon Review Sentiment - Tuned Model"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nEvaluation saved successfully!")
    print("Confusion matrix generated!")


# ==================================================
# 8. SAVE TRAINED MODEL AND THRESHOLD
# ==================================================

def save_model(model, threshold):

    print("\n[6/7] Saving trained model...")

    model_package = {
        "model": model,
        "threshold": threshold
    }

    joblib.dump(
        model_package,
        MODEL_FILE
    )

    print(f"Model saved: {MODEL_FILE}")


# ==================================================
# 9. PREDICT NEW PRODUCT REVIEWS
# ==================================================

def predict_review(model, threshold):

    print("\n" + "=" * 50)
    print("AMAZON REVIEW SENTIMENT PREDICTOR")
    print("=" * 50)

    print("Enter a review to predict its sentiment.")
    print("Type 'exit' to stop.\n")

    positive_index = list(
        model.classes_
    ).index("Positive")

    while True:

        review = input(
            "\nEnter product review: "
        ).strip()

        if review.lower() == "exit":

            print("\nPrediction session ended.")
            break

        if not review:

            print("Please enter a valid review.")
            continue

        probabilities = model.predict_proba(
            [review]
        )[0]

        positive_probability = probabilities[
            positive_index
        ]

        prediction = (
            "Positive"
            if positive_probability >= threshold
            else "Negative"
        )

        print("\nPrediction Result")
        print("-" * 35)

        print(f"Sentiment: {prediction}")

        print(
            f"Positive probability: "
            f"{positive_probability * 100:.2f}%"
        )

        print(
            f"Decision threshold: {threshold:.2f}"
        )

        print("-" * 35)


# ==================================================
# 10. MAIN FUNCTION
# ==================================================

def main():

    print("\n" + "=" * 55)

    print(
        " AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS"
    )

    print("=" * 55)

    # Load and clean dataset.

    df = load_dataset()

    df = clean_dataset(df)

    # Split data.

    X_train, X_test, y_train, y_test = split_dataset(
        df
    )

    # Train and tune.

    model, threshold = train_model(
        X_train,
        y_train
    )

    # Evaluate.

    evaluate_model(
        model,
        X_test,
        y_test,
        threshold
    )

    # Save.

    save_model(
        model,
        threshold
    )

    print("\n[7/7] PROJECT COMPLETED SUCCESSFULLY!")

    # Interactive predictions.

    predict_review(
        model,
        threshold
    )


# ==================================================
# PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print("\nPROJECT ERROR:")
        print(error)

        raise
