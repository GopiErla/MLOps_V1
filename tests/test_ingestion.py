from src.data.ingestion import load_data
df = load_data("src/data/Titanic-Dataset.csv")

print(df.head())