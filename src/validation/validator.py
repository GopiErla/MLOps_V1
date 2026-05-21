from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class DataValidator:

    REQUIRED_COLUMNS = [
        "Pclass",
        "Sex",
        "Age",
        "Fare",
        "Survived"
    ]

    def validate(self, df):

        logger.info("Starting data validation...")

        # Check required columns
        missing_columns = [
            col for col in self.REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        logger.info("Required columns validation passed.")

        # Check missing values
        null_counts = df[
            self.REQUIRED_COLUMNS
        ].isnull().sum()

        if null_counts.any():
            raise ValueError(
                f"Null values detected:\n{null_counts}"
            )

        logger.info("Missing value validation passed.")

        logger.info("Data validation completed successfully.")

        return True