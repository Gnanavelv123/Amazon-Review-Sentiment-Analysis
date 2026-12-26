# Amazon Product Review Sentiment Analysis

A Machine Learning project that classifies Amazon product reviews into **Positive** and **Negative** sentiments using Natural Language Processing (NLP), TF-IDF Vectorization, and Logistic Regression.

## Project Overview

Customer reviews help people understand product quality and customer satisfaction. Manually analyzing thousands of reviews can be time-consuming.

This project uses Machine Learning to automatically analyze review text and predict its sentiment.

## Objectives

- Load and preprocess Amazon product review data.
- Convert star ratings into sentiment labels.
- Extract text features using TF-IDF.
- Train a Logistic Regression classification model.
- Tune the classification threshold using validation data.
- Evaluate the model using classification metrics.
- Predict sentiment for new product reviews.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and cleaning |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning and evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Matplotlib | Confusion matrix visualization |
| Joblib | Model serialization |

## Dataset

**Dataset:** [Datafiniti Amazon Consumer Reviews](https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products)

The project uses `1429_1.csv`.

Important columns:
- `reviews.text` – Customer review text.
- `reviews.rating` – Customer star rating.

### Sentiment Mapping

| Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 3 stars | Excluded (Neutral) |
| 4–5 stars | Positive |

After preprocessing and duplicate removal:

- Total reviews: 33,126
- Positive reviews: 32,314
- Negative reviews: 812

The dataset is imbalanced, with substantially more positive than negative reviews.

## Machine Learning Workflow

1. Load the Amazon review dataset.
2. Remove missing and invalid records.
3. Clean review text and ratings.
4. Create Positive and Negative sentiment labels.
5. Split data into training and testing sets.
6. Convert review text into numerical features using TF-IDF.
7. Train a Logistic Regression model.
8. Tune the decision threshold using validation data.
9. Evaluate the final model on the test dataset.
10. Predict sentiment for new reviews.

## Model Performance

The tuned model was evaluated on a held-out test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 97.54% |
| Positive Precision | 98.84% |
| Positive Recall | 98.64% |
| Positive F1-score | 98.74% |
| Negative F1-score | 52% |
| Macro F1-score | 75% |

**Note:** Although overall accuracy is high, the model performs less effectively on negative reviews because of class imbalance. The negative-class F1-score highlights this limitation.

## Project Structure

```text
Amazon-Review-Sentiment-Analysis/
│
├── data/
│   └── 1429_1.csv
│
├── outputs/
│   ├── model_evaluation.txt
│   └── confusion_matrix.png
│
├── models/
│   └── sentiment_model.joblib
│
├── sentiment_analysis.py
├── inspect_dataset.py
├── requirements.txt
├── README.md
└── .gitignore
```

The dataset and trained model are kept locally and are not included in the GitHub repository.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Gnanavelv123/Amazon-Review-Sentiment-Analysis.git
```

### 2. Open the project folder

```bash
cd Amazon-Review-Sentiment-Analysis
```

### 3. Install dependencies

```bash
py -m pip install -r requirements.txt
```

### 4. Download the dataset

Download the Datafiniti Amazon Consumer Reviews dataset from Kaggle.

Place `1429_1.csv` inside the `data` folder.

### 5. Run the project

```bash
py sentiment_analysis.py
```

The program trains and evaluates the model, saves the evaluation report and confusion matrix, and starts an interactive review prediction session.

## Sample Predictions

| Product Review | Predicted Sentiment |
|---|---|
| Great value for money. Everything works perfectly. | Positive |
| Terrible product. It stopped working after two days. | Negative |
| Very disappointed with the quality. Complete waste of money. | Negative |
| The battery lasts long and the design looks beautiful. | Positive |

Predictions are model estimates and may not always match the actual meaning of a review.

## Future Improvements

- Increase the number of negative training examples.
- Improve detection of negative and mixed sentiment.
- Experiment with alternative classification algorithms.
- Explore advanced NLP techniques.
- Develop a web application for interactive sentiment analysis.

## Author

**Gnanavel**

GitHub: [Gnanavelv123](https://github.com/Gnanavelv123)

---

*This project was developed as part of a Machine Learning internship task to gain practical experience in Natural Language Processing and sentiment classification.*