from src.data.ingestion import load_data
from src.preprocessing.preprocess import Preprocessor

df = load_data("src/data/Titanic-Dataset.csv")

preprocessor = Preprocessor()

processed_df = preprocessor.preprocess(df)

print(processed_df.head())