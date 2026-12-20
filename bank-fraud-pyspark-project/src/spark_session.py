from pyspark.sql import SparkSession

def create_spark(app_name="BankFraudDetection"):
    """Create a local Spark session suitable for Colab CPU runtime."""
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
