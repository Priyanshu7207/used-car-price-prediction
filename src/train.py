"""Train and evaluate used-car price regression models.
Run from the project root: python src/train.py
"""
from pathlib import Path
import json, re, warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'used_cars.csv'
MODELS = ROOT / 'models'
REPORTS = ROOT / 'reports'
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
RANDOM_STATE = 42


def clean_data(path=DATA):
    df = pd.read_csv(path)
    df = df.copy()
    # Convert currency and mileage strings into numeric values.
    df['price'] = pd.to_numeric(df['price'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False), errors='coerce')
    df['milage'] = pd.to_numeric(df['milage'].astype(str).str.replace(' mi.', '', regex=False).str.replace(',', '', regex=False), errors='coerce')
    # Constant/near-constant clean_title field has no useful variation among observed values.
    # Drop it rather than treating missing values as a meaningful class.
    df = df.drop(columns=['clean_title'], errors='ignore')
    df = df.dropna(subset=['price'])
    # Remove exact duplicate rows, if any.
    df = df.drop_duplicates()
    return df


def make_preprocessor():
    numeric_features = ['model_year', 'milage']
    categorical_features = ['brand', 'model', 'fuel_type', 'transmission', 'accident']
    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=5, max_categories=50))
    ])
    return ColumnTransformer([
        ('num', numeric_pipe, numeric_features),
        ('cat', categorical_pipe, categorical_features)
    ])


def main():
    df = clean_data()
    features = ['model_year', 'milage', 'brand', 'model', 'fuel_type', 'transmission', 'accident']
    X = df[features]
    y = df['price'].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=RANDOM_STATE)

    models = {
        'Median baseline': DummyRegressor(strategy='median'),
        'Ridge Regression': Ridge(alpha=10.0),
        'Random Forest': RandomForestRegressor(n_estimators=60, min_samples_leaf=2, max_features=0.8, n_jobs=-1, random_state=RANDOM_STATE),
        'Extra Trees': ExtraTreesRegressor(n_estimators=60, min_samples_leaf=2, max_features=0.8, n_jobs=-1, random_state=RANDOM_STATE)
    }
    results = []
    fitted = {}
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for name, estimator in models.items():
        pipe = Pipeline([('preprocess', make_preprocessor()), ('model', estimator)])
        # Cross-validation is run on training data only.
        cv_result = cross_validate(pipe, X_train, y_train, cv=cv,
                                   scoring={'mae': 'neg_mean_absolute_error', 'r2': 'r2'},
                                   n_jobs=1, return_train_score=False)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append({
            'model': name,
            'cv_mae_mean': float(-cv_result['test_mae'].mean()),
            'cv_mae_std': float(cv_result['test_mae'].std()),
            'test_mae': float(mean_absolute_error(y_test, pred)),
            'test_rmse': float(np.sqrt(mean_squared_error(y_test, pred))),
            'test_r2': float(r2_score(y_test, pred))
        })
        fitted[name] = pipe

    # Select by lowest mean cross-validation MAE; report held-out test metrics separately.
    best_name = min(results, key=lambda r: r['cv_mae_mean'])['model']
    best_pipe = fitted[best_name]
    joblib.dump(best_pipe, MODELS / 'best_pipeline.joblib')
    pd.DataFrame(results).sort_values('cv_mae_mean').to_csv(REPORTS / 'model_results.csv', index=False)

    # Held-out predictions support residual/error analysis.
    best_pred = best_pipe.predict(X_test)
    error_df = X_test.copy()
    error_df['actual_price'] = y_test.values
    error_df['predicted_price'] = best_pred
    error_df['absolute_error'] = np.abs(error_df['actual_price'] - error_df['predicted_price'])
    error_df.to_csv(REPORTS / 'test_predictions.csv', index=False)

    summary = {
        'rows_after_cleaning': int(len(df)),
        'features_used': features,
        'target': 'price',
        'train_rows': int(len(X_train)),
        'test_rows': int(len(X_test)),
        'random_state': RANDOM_STATE,
        'best_model_by_cv_mae': best_name,
        'metrics': results,
        'data_note': 'Source URL and licence must be confirmed from the original Kaggle page before submission.'
    }
    (REPORTS / 'training_summary.json').write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(results).sort_values('cv_mae_mean').to_string(index=False))
    print(f'Best model by CV MAE: {best_name}')
    print(f'Saved pipeline: {MODELS / "best_pipeline.joblib"}')

if __name__ == '__main__':
    main()
