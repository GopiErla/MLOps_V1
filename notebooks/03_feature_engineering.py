# Databricks notebook source

import os

_nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
_bundle_root = "/Workspace" + _nb_path.rsplit("/notebooks/", 1)[0]
os.chdir(_bundle_root)

from src.data.ingestion import load_data
from src.preprocessing.preprocess import Preprocessor
from src.features.feature_engineering import FeatureEngineer

df = load_data()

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
