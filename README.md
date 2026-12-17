# Used Car Price Prediction System

A supervised machine-learning regression project using the supplied `used_cars.csv` file. The target is `price`.

## Project question
Can a vehicle's listed price be estimated from its brand, model, model year, mileage, fuel type, engine, transmission, and accident history?

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\\Scripts\\activate     # Windows
pip install -r requirements.txt
```

## Explore the data
```bash
python src/eda.py
```
This creates summary statistics and figures under `reports/`.

## Train and evaluate
Run from the project root:
```bash
python src/train.py
```
This creates `models/best_pipeline.joblib` and evaluation files in `reports/`.

## Run the app
```bash
streamlit run app/streamlit_app.py
```

## Repository structure
- `data/used_cars.csv`: supplied dataset
- `src/train.py`: cleaning, preprocessing, cross-validation, model training and test evaluation
- `models/best_pipeline.joblib`: saved full preprocessing + estimator pipeline (generated after training)
- `app/streamlit_app.py`: Streamlit prediction app
- `reports/`: results and report materials

## Data and licence note
The CSV alone does not prove its original Kaggle source, author, collection method, or licence. Add the exact Kaggle dataset URL, author, dataset version/access date, and licence here after checking the original Kaggle page. Do not claim a licence that you have not verified.

## Reproducibility
The training script uses a fixed random seed (42), an 80/20 train-test split, and 5-fold cross-validation on the training portion. The held-out test set is used for final metrics only.

## Docker (optional)
```bash
docker build -t used-car-price-app .
docker run -p 8501:8501 used-car-price-app
```

## Limitations
The file appears to represent US used-car listings (USD prices and miles). Predictions should not be treated as Nepal-market valuations. Dataset size, category coverage, missing values, possible outliers, and the source's collection process limit generalization.
