from pyspark.sql import SparkSession
import logging

from src.utils.config_loader import load_config

logger = logging.getLogger(__name__)

def load_data():

    logger.info("Loading dataset...")

    config = load_config("configs/config.yml")

    data_path = config["data"]["data_path"]

    logger.info(f"Reading dataset from: {data_path}")

    spark = SparkSession.getActiveSession()

    df = spark.read.csv(
        data_path,
        header=True,
        inferSchema=True
    ).toPandas()

    logger.info(
        f"Dataset loaded successfully with shape: {df.shape}"
    )

    return df
