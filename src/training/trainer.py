import os
import joblib
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config

logger = setup_logger(__name__)

class Trainer:

    def __init__(self):

        self.config = load_config(
            "configs/config.yml"
        )

    def train(self, df):

        logger.info("Starting model training...")

        target_col = self.config["data"]["target_column"]

        features = self.config["features"]["input_features"] + [
            "FamilySize",
            "IsAlone",
            "FamilyFare"
        ]

        X = df[features]
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config["training"]["test_size"],
            random_state=self.config["training"]["random_state"]
        )

        logger.info("Train-test split completed.")

        model = RandomForestClassifier(
            n_estimators=self.config["training"]["n_estimators"],
            max_depth=self.config["training"]["max_depth"],
            random_state=self.config["training"]["random_state"]
        )

        mlflow.set_experiment("/Users/pavankalyanbali999@gmail.com/Titanic_MLOps")

        with mlflow.start_run():

            logger.info("Training RandomForest model...")

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            logger.info(
                f"Model accuracy: {accuracy}"
            )

            # Log metrics
            mlflow.log_metric(
                "accuracy",
                accuracy
            )

            # Log parameters
            mlflow.log_params(
                self.config["training"]
            )

            # Log model
            mlflow.sklearn.log_model(
                model,
                artifact_path="model"
            )

            logger.info(
                "MLflow logging completed."
            )

            # Save local model
            os.makedirs("models", exist_ok=True)

            joblib.dump(
                model,
                "models/model.pkl"
            )

            logger.info(
                "Model saved locally."
            )

        logger.info(
            "Training pipeline completed successfully."
        )

        return model, accuracy