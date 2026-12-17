from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = ROOT / 'models' / 'best_pipeline.joblib'

st.set_page_config(page_title='Used Car Price Predictor', page_icon='🚗', layout='centered')
st.title('🚗 Used Car Price Predictor')
st.write('Enter the vehicle details to estimate its price. This estimate reflects patterns in the supplied dataset and is not a guaranteed market offer.')

if not PIPELINE_PATH.exists():
    st.error('The trained model was not found. Run `python src/train.py` from the project root first.')
    st.stop()

model = joblib.load(PIPELINE_PATH)

@st.cache_data
def load_options():
    df = pd.read_csv(ROOT / 'data' / 'used_cars.csv')
    return df

df = load_options()

def choices(col, fallback):
    vals = sorted(df[col].dropna().astype(str).unique().tolist())
    return vals if vals else fallback

brands = choices('brand', ['Toyota'])
brand = st.selectbox('Brand', brands)
brand_rows = df[df['brand'].astype(str) == brand]
models = sorted(brand_rows['model'].dropna().astype(str).unique().tolist())
model_name = st.selectbox('Model', models if models else choices('model', ['Other']))
year_min = int(df['model_year'].min())
year_max = int(df['model_year'].max())
model_year = st.number_input('Model year', min_value=year_min, max_value=year_max, value=min(2020, year_max))
mileage = st.number_input('Mileage (miles)', min_value=0, max_value=1000000, value=50000, step=1000)
fuel_type = st.selectbox('Fuel type', choices('fuel_type', ['Gasoline']))
engine = st.selectbox('Engine', choices('engine', ['Unknown']))
transmission = st.selectbox('Transmission', choices('transmission', ['Automatic']))
accident = st.selectbox('Accident history', choices('accident', ['None reported', 'At least 1 accident or damage reported']))

if st.button('Estimate price', type='primary'):
    row = pd.DataFrame([{
        'model_year': model_year,
        'milage': mileage,
        'brand': brand,
        'model': model_name,
        'fuel_type': fuel_type,
        'engine': engine,
        'transmission': transmission,
        'accident': accident
    }])
    prediction = float(model.predict(row)[0])
    st.success(f'Estimated price: ${prediction:,.0f}')
    st.caption('This is a machine-learning estimate, not a professional vehicle valuation.')
