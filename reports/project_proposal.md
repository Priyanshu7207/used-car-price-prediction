# Project Proposal: Used Car Price Prediction System

## 1. Problem and motivation
Used-car prices vary with vehicle age, mileage, brand, model, engine, fuel type, transmission, and accident history. Buyers and sellers may find it difficult to estimate a reasonable listing price from these details. This project will develop a regression model that estimates a vehicle's price from the features available in the supplied dataset.

## 2. Objective
The main objective is to train and evaluate a machine-learning pipeline that predicts the listed price of a used car. The project will compare a simple baseline with multiple regression approaches and expose the selected trained pipeline through a small Streamlit application.

## 3. Dataset
The supplied CSV contains 4,009 rows and 12 columns. The target is `price`. Candidate predictors are `brand`, `model`, `model_year`, `milage`, `fuel_type`, `transmission`, and `accident`. The `clean_title` field has only one observed non-missing category and will be excluded from the initial model because it has no useful observed variation. The source URL, author, licence, and collection details must be verified from the original Kaggle page before final submission.

## 4. Machine-learning approach
This is supervised learning, specifically regression. The project will use a median DummyRegressor as a baseline and compare Ridge Regression, Random Forest Regressor, and Extra Trees Regressor. An 80/20 train-test split will be created using a fixed random seed. Five-fold cross-validation on the training set will support model selection.

## 5. Evaluation
The primary comparison metric will be Mean Absolute Error (MAE), because it expresses the average absolute prediction error in the same currency unit as the target. RMSE will show the effect of larger errors, and R-squared will describe the proportion of target variation explained by the model. Final test metrics will be calculated once on the held-out test set. Residuals and absolute errors will be examined to identify where predictions perform poorly.

## 6. Deliverable
The final deliverable will include an organized Git repository, reproducible training script, saved complete preprocessing-and-model pipeline, Streamlit application, 4–6 page report, and 10-minute presentation. Docker can be included as an optional reproducibility bonus.

## 7. Risks and limitations
The dataset has missing values in `fuel_type` and `accident`, a constant/mostly missing `clean_title` field, high-cardinality categories, and a strongly right-skewed price distribution. The dataset appears to use USD and miles and should not be presented as a model of Nepal's used-car market. The original data source and licence must be confirmed.
