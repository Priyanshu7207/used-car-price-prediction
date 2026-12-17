# CRISP-DM Workflow

1. **Business understanding:** Estimate used-car listing prices from vehicle details. This is an educational estimate, not a certified valuation.
2. **Data understanding:** Inspect 4,009 records and 12 columns; review distributions, missingness, duplicates, unique categories, and the price target's long right tail. Run `python src/eda.py` to generate charts and summary.
3. **Data preparation:** Parse price and mileage strings into numeric values; drop the constant/mostly missing `clean_title`; remove exact duplicates; use imputers and one-hot encoding inside a scikit-learn pipeline. Select a manageable initial feature set.
4. **Modelling:** Compare median DummyRegressor, Ridge Regression, Random Forest, and Extra Trees. Use five-fold cross-validation on training data.
5. **Evaluation:** Report MAE, RMSE, and R-squared on the held-out test partition; inspect prediction-level errors and discuss weak generalization.
6. **Deployment:** Save the full preprocessing/model pipeline and load it in Streamlit. Include reproducible setup and optional Docker instructions.
