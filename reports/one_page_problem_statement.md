# One-Page Problem Statement: Used Car Price Prediction

## Background
Used-car listing prices differ according to vehicle features such as manufacturer, model, age, mileage, fuel type, transmission, and accident history. Estimating a reasonable listing price from these details can be difficult for buyers and sellers.

## Problem
The project addresses the problem of estimating a used car's listed price from the vehicle information available in a dataset. The task is framed as supervised regression because the dataset contains a numerical target column named `price`.

## Aim and objectives
The aim is to build and evaluate a reproducible machine-learning system that predicts used-car listing prices. The objectives are to (1) understand and clean the dataset, (2) perform exploratory data analysis, (3) establish a simple baseline, (4) compare multiple regression model families, (5) evaluate generalization using a held-out test set and cross-validation, and (6) deploy the selected full pipeline through a Streamlit application.

## Data
The supplied CSV contains 4,009 rows and 12 columns. The target is `price`. Initial predictors are `brand`, `model`, `model_year`, `milage`, `fuel_type`, `transmission`, and `accident`. The `price` and `milage` columns require numeric parsing. Missing values exist in `fuel_type`, `accident`, and `clean_title`; the last field is excluded from the initial model because its observed values have only one category. The original Kaggle URL, author, licence, and data collection details must be verified and cited before final submission.

## Method and evaluation
The project follows CRISP-DM. A median DummyRegressor is the baseline. Ridge Regression, Random Forest, and Extra Trees are compared. An 80/20 train-test split and five-fold cross-validation on the training data are used. MAE is the primary metric; RMSE and R-squared provide additional views of error and fit.

## Expected output
The outputs are a documented Git repository, EDA and preprocessing evidence, model comparison, error analysis, saved scikit-learn pipeline, working Streamlit application, 4–6 page report, and 10-minute presentation. Predictions are limited by the dataset's scope and should not be interpreted as Nepal-market valuations because the supplied prices and mileage appear to use US units.
