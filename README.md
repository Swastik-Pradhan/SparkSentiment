# SparkSentiment (IMDB Sentiment Analysis)

This repository implements a lightweight Data Pipeline and Machine Learning workflow for analyzing sentiment in the IMDB Movie Reviews dataset. It follows a **Medallion Architecture** (Bronze, Silver, Gold layers) using `pandas` and Parquet files, culminating in a Natural Language Processing (NLP) model trained with `scikit-learn`.

## 📁 Project Structure

The project is structured into four main sequential scripts:

1. **`bronze_layer.py`** 
   * **Purpose**: Ingestion of raw data.
   * **Action**: Reads the raw `IMDB Dataset.csv`, inspects the structure, and saves it in a columnar format as `bronze_imdb.parquet`.
2. **`silver_layer.py`**
   * **Purpose**: Data cleaning and normalization.
   * **Action**: Loads the bronze data, removes duplicates and missing values, converts sentiments to lowercase, sanitizes the review text (removing special characters and numbers), and saves it as `silver_imdb.parquet`.
3. **`gold_layer.py`**
   * **Purpose**: Feature engineering and business-level aggregation.
   * **Action**: Loads the silver data, calculates the `review_length` for each review, computes summary statistics (counts of each sentiment), and saves the final enriched dataset as `gold_imdb.parquet`.
4. **`ml_pipeline.py`**
   * **Purpose**: Machine Learning training and evaluation.
   * **Action**: Loads the gold dataset and takes a sample of 10,000 records. Uses a `TfidfVectorizer` to convert text into numerical features, trains a `LogisticRegression` model, evaluates the accuracy on a test set, and exports the final model and vectorizer as `imdb_sentiment_model.pkl`.

## 🚀 Getting Started

### Prerequisites

You need Python 3 installed along with the following libraries:
- `pandas`
- `scikit-learn`
- `pyarrow` or `fastparquet` (for handling `.parquet` files)

You can install the dependencies via pip:
```bash
pip install pandas scikit-learn pyarrow
```

You also need the raw dataset file **`IMDB Dataset.csv`** present in the root directory before running the pipeline.

### Running the Pipeline

Execute the scripts sequentially to process the data from raw text to a trained ML model:

```bash
# 1. Ingest raw data
python bronze_layer.py

# 2. Clean and process data
python silver_layer.py

# 3. Create enriched/aggregated data
python gold_layer.py

# 4. Train the ML model
python ml_pipeline.py
```

## 📊 Outputs

- **`bronze_imdb.parquet`**: Raw data converted to Parquet.
- **`silver_imdb.parquet`**: Cleaned data without duplicates or special characters.
- **`gold_imdb.parquet`**: Final enriched dataset with feature columns like review length.
- **`imdb_sentiment_model.pkl`**: A serialized dictionary containing the trained Logistic Regression `model` and the TF-IDF `vectorizer`.

## 🧠 Machine Learning Details

The ML pipeline leverages a simple yet effective approach:
- **Text Vectorization**: TF-IDF (Term Frequency-Inverse Document Frequency) restricted to the top 1000 features and excluding English stop words.
- **Algorithm**: Logistic Regression (max_iter=100).
- **Evaluation**: The script splits the data into an 80/20 train-test split and outputs sample predictions alongside the final accuracy score.
