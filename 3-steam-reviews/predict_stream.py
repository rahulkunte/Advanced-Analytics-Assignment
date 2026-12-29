"""Predict the sentiment of reviews arriving on a socket, one JSON object per line."""

import argparse
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json

SCHEMA = "review_id LONG, review_text STRING, label INT"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=7778)
    args = parser.parse_args()

    spark = SparkSession.builder.master("local[*]").appName("steam-reviews").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    model = PipelineModel.load(str(Path(__file__).with_name("model")))

    lines = spark.readStream.format("socket").options(host=args.host, port=args.port).load()
    reviews = lines.select(from_json(col("value"), SCHEMA).alias("review")).select("review.*")
    predictions = model.transform(reviews.dropna(subset=["review_text"]))
    query = (
        predictions.select("review_id", "review_text", "label", "prediction")
        .writeStream.format("console")
        .trigger(processingTime="10 seconds")
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    main()
