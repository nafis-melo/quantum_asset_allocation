# Libraries -------------------------------------------------------------------
from pathlib import Path
import json
import requests
import pandas as pd
from io import StringIO
import glob



# Path ------------------------------------------------------------------------
DATA_DIR = "0___data"



# Ticker ----------------------------------------------------------------------
tickers = pd.read_parquet(DATA_DIR + "/tickers.parquet")



# Analyse the number os ETFs per country --------------------------------------
# A table aggregating the number per country
tickers[tickers['type'] == 'ETF'].groupby('region').size().reset_index(name='count').sort_values('count', ascending=False)



# Filtered tickers after analysis: exclude India, Belgium, China
# More filters are needed to exclude BDRs in Brasil, but we keep them for now as they are not many and we don't have a good way to exclude them
tickers = tickers[(tickers.get('type')=='ETF') & (~tickers.get('region').isin(['India','Belgium','China']))]['symbol'].dropna().unique().tolist()



# API Token -------------------------------------------------------------------
# It should be a premium api key in alphakey
with open("0___data/config.json", 'r', encoding='utf-8') as file:
  cfg = file.read()
data = json.loads(cfg)
api_key = data.get("ALPHAVANTAGE_API_KEY")



# Get timeseries data ---------------------------------------------------------
# For each ticker, create data/<ticker>.parquet if not exists
for ticker in tickers:
  try:
    out_file = Path(DATA_DIR + f"/data/{ticker}.parquet")
    if not out_file.exists():
      url = "https://www.alphavantage.co/query"
      params = {"function": "TIME_SERIES_DAILY_ADJUSTED", "symbol": ticker, "outputsize": "full", "apikey": api_key, "datatype": "csv"}
      r = requests.get(url, params=params, timeout=30)
      df = pd.read_csv(StringIO(r.text))
      # expect columns: timestamp, open, high, low, close, adjusted_close, volume
      df = df.rename(columns={c:c.strip() for c in df.columns})
      df['date'] = pd.to_datetime(df['timestamp']).dt.date
      df['price'] = pd.to_numeric(df['adjusted_close'], errors='coerce')
      df = df[['date','price']].dropna()
      df = df.sort_values('date')
      # compute returns as price/shift(price)-1, replace NA with 0 per R
      df['return'] = df['price'].pct_change().fillna(0)
      df['ticker'] = ticker
      df = df[['date','ticker','return']]
      df.to_parquet(out_file, index=False)
      print(f"Wrote {out_file} rows={len(df)}")
  except Exception as e:
    print(f"Failed {ticker}: {e}")



# Combine per-ticker files into returns.parquet -------------------------------
files = glob.glob(DATA_DIR + '/data/*.parquet')
files = [f for f in files if not f.endswith('returns.parquet') and not f.endswith('interest_rates.parquet') and not f.endswith('tickers.parquet')]
frames = []
for f in files:
  tmp = pd.read_parquet(f)
  frames.append(tmp)
returns = pd.concat(frames, ignore_index=True)



# Data sanitity, remove invalid ticker ----------------------------------------
cumulated_returns = returns.groupby('ticker').agg(
    total_return=('return', lambda x: (1 + x).prod() - 1),
    max_return=('return', 'max'),
    min_return=('return', 'min')
).reset_index()
invalid_tickers = cumulated_returns[
    (cumulated_returns['total_return'] == -1) | 
    (cumulated_returns['total_return'] > 1000) | 
    (cumulated_returns['max_return'] > 1) | 
    (cumulated_returns['min_return'] == -1)
]['ticker']
returns = returns[~returns['ticker'].isin(invalid_tickers)]

# Save the data
returns.to_parquet(DATA_DIR + '/data/returns.parquet', index=False)



# Get Interest Rates ----------------------------------------------------------

# Brazilian Rates
parts = []
years = list(range(1986, pd.Timestamp.now().year + 1))
for y in years:
  di = f"01/01/{y}"
  df_date = pd.Timestamp.now().strftime('%d/%m/%Y') if y == max(years) else f"31/12/{y}"
  url = ("https://api.bcb.gov.br/dados/serie/bcdata.sgs.11/dados?formato=json" f"&dataInicial={di}&dataFinal={df_date}")
  try:
    r = requests.get(url, timeout=30)
    j = r.json()
    if j:
      parts.extend(j)
  except Exception:
      pass
df = pd.DataFrame(parts)
df = df.drop_duplicates()
df['date'] = pd.to_datetime(df['data'], dayfirst=True).dt.date
df['interest_rate'] = pd.to_numeric(df['valor'], errors='coerce')/100
df['region'] = 'Brazil'
br = df[['date','region','interest_rate']]

# World Rates
url = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_KEI@DF_KEI,4.0/.M.IR3TIB....?dimensionAtObservation=AllDimensions&format=csvfilewithlabels")
r = requests.get(url, timeout=30)
oecd = pd.read_csv(StringIO(r.text))
oecd = oecd.rename(columns={c:c.strip() for c in oecd.columns})
oecd['date'] = pd.to_datetime(oecd['TIME_PERIOD'].astype(str) + '-01').dt.date
oecd = oecd.rename(columns={'Reference area':'region','OBS_VALUE':'interest_rate'})
oecd['interest_rate'] = pd.to_numeric(oecd['interest_rate'], errors='coerce')/100/252
oecd = oecd[['date', 'region', 'interest_rate']]

# Combine rates
rates = pd.concat([br, oecd], ignore_index=True, sort=False)

# Complete the dates 
all_dates = pd.date_range(start = rates['date'].min(), end = rates['date'].max(), freq='D').date
regions = rates['region'].unique()
rows = []
for region in regions:
  sub = rates[rates['region']==region][['date','interest_rate']].set_index('date').reindex(all_dates)
  # In the brasillian case, fill with 0 because the rates are just computed in weekdays
  if region == 'Brazil':
    sub['interest_rate'] = sub['interest_rate'].fillna(0)
  else:
    sub['interest_rate'] = sub['interest_rate'].ffill()
  for dt, val in sub['interest_rate'].items():
    rows.append({'date':pd.to_datetime(dt).date(),'region':region,'interest_rate':val})
rates_df = pd.DataFrame(rows)

# Save the data in parquet
rates_df = rates_df[rates_df['interest_rate'].isna() == False]
rates_df.to_parquet(DATA_DIR + '/data/interest_rates.parquet', index=False)
