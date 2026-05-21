# Titanic MLOps with Databricks

This repository contains a production-style machine learning pipeline for the Titanic survival prediction problem. The project is organized as an MLOps workflow with modular Python code, configuration-driven training, unit tests, MLflow experiment tracking, and Databricks Asset Bundles for deployment and orchestration.

## Project Overview

The goal of this project is to demonstrate how a machine learning solution can move from local development to a repeatable cloud workflow. Instead of keeping all logic inside one notebook, the pipeline is split into reusable modules under `src/`, tested with `pytest`, packaged as a Python wheel, and deployed to Databricks as a workflow.

The pipeline performs:

- Data ingestion from the Titanic dataset
- Data preprocessing and missing value handling
- Feature engineering
- Data validation
- Model training using a Random Forest classifier
- MLflow metric, parameter, and model logging
- Model artifact saving
- Databricks workflow orchestration

## Tech Stack

- Python
- Pandas
- PySpark / Databricks Connect
- Scikit-learn
- MLflow
- PyYAML
- Joblib
- Pytest
- Databricks Asset Bundles

## Repository Structure

```text
.
├── configs/
│   └── config.yml                  # Training, data, feature, and logging configuration
├── data/
│   └── Titanic-Dataset.csv          # Input dataset
├── models/
│   └── model.pkl                    # Saved trained model artifact
├── notebooks/
│   ├── 01_data_ingestion.py         # Databricks task: data loading
│   ├── 02_preprocessing.py          # Databricks task: preprocessing
│   ├── 03_feature_engineering.py    # Databricks task: feature engineering
│   └── 04_training.py               # Databricks task: training and MLflow logging
├── resources/
│   └── titanic_pipeline.yml         # Databricks workflow definition
├── src/
│   ├── data/                        # Data loading logic
│   ├── preprocessing/               # Data preprocessing logic
│   ├── features/                    # Feature engineering logic
│   ├── training/                    # Model training logic
│   ├── validation/                  # Data validation logic
│   └── utils/                       # Config and logging utilities
├── tests/                           # Unit tests
├── databricks.yml                   # Databricks Asset Bundle configuration
├── requirements.txt                 # Python dependencies
├── setup.py                         # Python package setup
└── README.md
```

## MLOps Workflow

This project follows a simple but practical MLOps lifecycle:

1. **Source control**
   The code, configuration, tests, and workflow definitions are stored in Git and pushed to GitHub.

2. **Modular pipeline code**
   Pipeline logic is separated into Python modules so it can be tested, reused, and packaged.

3. **Configuration management**
   Training parameters, data paths, feature lists, and logging settings are defined in `configs/config.yml`.

4. **Testing**
   Unit tests are included under `tests/` to validate ingestion, preprocessing, feature engineering, training, and validation behavior.

5. **Experiment tracking**
   MLflow tracks training parameters, accuracy, and the trained model.

6. **Packaging**
   The project can be built as a Python wheel and installed inside Databricks jobs.

7. **Orchestration**
   Databricks Workflows run the pipeline tasks in order:
   `ingestion -> preprocessing -> feature_engineering -> training`.

8. **Deployment**
   Databricks Asset Bundles define the workflow and make deployment repeatable across environments.

## Databricks Integration

This repository uses Databricks Asset Bundles to define and deploy the ML pipeline.

The main bundle file is:

```text
databricks.yml
```

It defines:

- Bundle name: `titanic-mlops`
- Wheel artifact build command
- Databricks workspace target
- Included workflow resource files
- Deployment target named `dev`

The workflow definition is stored in:

```text
resources/titanic_pipeline.yml
```

It defines a Databricks job named:

```text
Titanic_MLOps_Pipeline
```

The job contains four dependent tasks:

| Task | Purpose |
| --- | --- |
| `ingestion` | Reads the Titanic CSV dataset |
| `preprocessing` | Handles missing values and encodes categorical fields |
| `feature_engineering` | Creates `FamilySize`, `IsAlone`, and `FamilyFare` |
| `training` | Trains the model and logs results to MLflow |

The workflow uses the built wheel package:

```text
../dist/titanic_mlops-0.1-py3-none-any.whl
```

This allows Databricks to run the same package code that is developed and tested locally.

## MLflow Tracking

The training module uses MLflow to track the model training run.

During training, the pipeline logs:

- Model accuracy
- Training parameters from `configs/config.yml`
- Scikit-learn model artifact

The model used is:

```text
RandomForestClassifier
```

The local trained model is also saved to:

```text
models/model.pkl
```

## Configuration

The pipeline is controlled through:

```text
configs/config.yml
```

Current configurable values include:

- `test_size`
- `random_state`
- `n_estimators`
- `max_depth`
- `target_column`
- `data_path`
- input features
- logging level

This keeps pipeline behavior separate from source code and makes it easier to update training behavior without editing Python modules.

## Local Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install the project package locally:

```bash
pip install -e .
```

## Run Tests

Run the test suite with:

```bash
pytest
```

## Build the Package

Build the Python wheel:

```bash
python -m build
```

The generated package will be placed in:

```text
dist/
```

## Deploy with Databricks Asset Bundles

Make sure the Databricks CLI is installed and authenticated.

Validate the bundle:

```bash
databricks bundle validate
```

Deploy the bundle:

```bash
databricks bundle deploy
```

Run the Databricks workflow:

```bash
databricks bundle run titanic_pipeline
```

## GitHub Workflow

After making changes:

```bash
git add .
git commit -m "Update project"
git push
```

## Future Improvements

- Add model registry integration with MLflow Model Registry or Unity Catalog
- Add automated CI/CD using GitHub Actions
- Add data quality checks with Great Expectations or custom validation rules
- Add model performance threshold checks before deployment
- Add environment-specific Databricks targets such as `dev`, `staging`, and `prod`
- Add monitoring for model drift and data drift
- Store large datasets and models in cloud storage instead of Git

## Summary

This project demonstrates an end-to-end MLOps structure using Databricks, MLflow, Python packaging, tests, and workflow orchestration. It is designed as a practical learning project for building reliable and repeatable machine learning pipelines.
