from src.data.ingestion import load_data
from src.preprocessing.preprocess import Preprocessor
from src.features.feature_engineering import FeatureEngineer

df = load_data("src/data/Titanic-Dataset.csv")

preprocessor = Preprocessor()
processed_df = preprocessor.preprocess(df)

feature_engineer = FeatureEngineer()

featured_df = feature_engineer.engineer_features(
    processed_df
)

print(
    featured_df[
        ["FamilySize", "IsAlone", "FamilyFare"]
    ].head()
)