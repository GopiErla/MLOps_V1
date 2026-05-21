from src.utils.logger import setup_logger

logger = setup_logger(__name__)

class FeatureEngineer:

    def engineer_features(self, df):

        logger.info("Starting feature engineering...")

        # Create FamilySize feature
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

        logger.info("Created FamilySize feature.")

        # Create IsAlone feature
        df["IsAlone"] = (
            df["FamilySize"] == 1
        ).astype(int)

        logger.info("Created IsAlone feature.")

        # Create FamilyFare feature
        df["FamilyFare"] = (
            df["Fare"] / df["FamilySize"]
        )

        logger.info("Created FamilyFare feature.")

        logger.info("Feature engineering completed successfully.")

        return df