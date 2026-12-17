"""Generate basic EDA figures and dataset audit summary."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports'/'figures'; OUT.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(ROOT/'data'/'used_cars.csv')
price=pd.to_numeric(df['price'].astype(str).str.replace('$','',regex=False).str.replace(',','',regex=False),errors='coerce')
mileage=pd.to_numeric(df['milage'].astype(str).str.replace(' mi.','',regex=False).str.replace(',','',regex=False),errors='coerce')
fig,ax=plt.subplots(); ax.hist(price.dropna(),bins=40); ax.set_title('Used-car price distribution'); ax.set_xlabel('Price (USD)'); ax.set_ylabel('Number of listings'); fig.tight_layout(); fig.savefig(OUT/'price_distribution.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(); ax.boxplot(price.dropna(),vert=False); ax.set_title('Used-car price boxplot'); ax.set_xlabel('Price (USD)'); fig.tight_layout(); fig.savefig(OUT/'price_boxplot.png',dpi=160); plt.close(fig)
fig,ax=plt.subplots(); ax.scatter(mileage,price,alpha=.35); ax.set_title('Price vs mileage'); ax.set_xlabel('Mileage (miles)'); ax.set_ylabel('Price (USD)'); fig.tight_layout(); fig.savefig(OUT/'price_vs_mileage.png',dpi=160); plt.close(fig)
missing=df.isna().sum().sort_values(ascending=False); missing=missing[missing>0]
fig,ax=plt.subplots(); missing.plot(kind='bar',ax=ax); ax.set_title('Missing values by column'); ax.set_ylabel('Missing rows'); fig.tight_layout(); fig.savefig(OUT/'missing_values.png',dpi=160); plt.close(fig)
summary={'rows':len(df),'columns':len(df.columns),'duplicate_rows':int(df.duplicated().sum()),'missing_values':{k:int(v) for k,v in df.isna().sum().items()},'price_summary':price.describe(percentiles=[.25,.5,.75,.9,.95,.99]).to_dict(),'mileage_summary':mileage.describe().to_dict(),'unique_values':{k:int(v) for k,v in df.nunique().items()}}
import json
(ROOT/'reports'/'eda_summary.json').write_text(json.dumps(summary,indent=2,default=float))
print('EDA figures and summary saved to reports/.')
