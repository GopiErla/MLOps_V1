from sklearn.preprocessing import LabelEncoder
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class Preprocessor:

    def __init__(self):
        self.label_encoder = LabelEncoder()

    def preprocess(self, df):

        logger.info("Starting preprocessing...")

        # Handle missing Age values
        df["Age"] = df["Age"].fillna(df["Age"].median())

        logger.info("Filled missing Age values.")

        # Handle missing Embarked values
        df["Embarked"] = df["Embarked"].fillna(
            df["Embarked"].mode()[0]
        )

        logger.info("Filled missing Embarked values.")

        # Encode Sex column
        df["Sex"] = self.label_encoder.fit_transform(df["Sex"])

        logger.info("Encoded Sex column.")

        logger.info("Preprocessing completed successfully.")

        return df