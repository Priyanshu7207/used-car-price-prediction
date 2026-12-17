# Data Dictionary

| Field | Meaning based on field name/sample values | Treatment in current model |
|---|---|---|
| brand | Vehicle manufacturer | Categorical predictor |
| model | Vehicle model/trim text | Categorical predictor; infrequent levels grouped by encoder |
| model_year | Model/manufacture year | Numeric predictor |
| milage | Odometer mileage, recorded in miles | Parsed to numeric; numeric predictor |
| fuel_type | Fuel category | Categorical predictor; missing values imputed in pipeline |
| engine | Engine description | Not used in the current model; may require feature extraction |
| transmission | Transmission description | Categorical predictor; infrequent levels grouped |
| ext_col | Exterior colour | Not used in current model |
| int_col | Interior colour | Not used in current model |
| accident | Accident/damage report category | Categorical predictor; missing values imputed in pipeline |
| clean_title | Clean-title indicator | Excluded: observed non-missing value is only `Yes`, so no observed variation |
| price | Listing price, formatted as USD | Target; parsed to numeric |

Descriptions are inferred from field names and sample values. Confirm meanings against the original Kaggle documentation before final submission.
