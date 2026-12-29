"""Train a sentiment model on Steam reviews and save it for predict_stream.py."""

from pathlib import Path

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import IDF, CountVectorizer, StopWordsRemover, Tokenizer
from pyspark.sql import SparkSession
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).parent
SPLITS = 5


def build_pipeline() -> Pipeline:
    return Pipeline(
        stages=[
            Tokenizer(inputCol="review_text", outputCol="words"),
            StopWordsRemover(inputCol="words", outputCol="kept_words"),
            CountVectorizer(inputCol="kept_words", outputCol="counts"),
            IDF(inputCol="counts", outputCol="features"),
            LogisticRegression(),
        ]
    )


def score(train, test) -> dict:
    predictions = build_pipeline().fit(train).transform(test)
    result = predictions.select("label", "prediction", "probability").toPandas()
    positive = [probability[1] for probability in result["probability"]]
    return {
        "accuracy": accuracy_score(result["label"], result["prediction"]),
        "accuracy if always positive": result["label"].mean(),
        "balanced accuracy": balanced_accuracy_score(result["label"], result["prediction"]),
        "ROC AUC": roc_auc_score(result["label"], positive),
    }


def main() -> None:
    spark = SparkSession.builder.master("local[*]").appName("steam-reviews").getOrCreate()
    spark.sparkContext.setLogLevel("OFF")

    reviews = pd.read_csv(HERE / "reviews.csv").drop_duplicates("review_id")
    data = spark.createDataFrame(reviews[["review_id", "review_text", "label"]]).cache()

    scores = [score(*data.randomSplit([0.7, 0.3], seed=seed)) for seed in range(SPLITS)]
    print(f"Average over {SPLITS} random 70/30 splits of {len(reviews)} reviews:")
    print(pd.DataFrame(scores).mean().round(2).to_string())

    build_pipeline().fit(data).write().overwrite().save(str(HERE / "model"))


if __name__ == "__main__":
    main()
