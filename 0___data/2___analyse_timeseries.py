# Libraries -------------------------------------------------------------------
from pathlib import Path
import pandas as pd
import numpy as np
import datetime



# Paths -----------------------------------------------------------------------
DATA_DIR = "0___data"



# Load data -------------------------------------------------------------------
# Tickers
tickers = pd.read_parquet(DATA_DIR + "/tickers.parquet")

# Returns
returns = pd.read_parquet(DATA_DIR + "/data/returns.parquet")
returns['date'] = pd.to_datetime(returns['date']).dt.date

# Interest Rates
rates = pd.read_parquet(DATA_DIR + "/data/interest_rates.parquet")
rates['date'] = pd.to_datetime(rates['date']).dt.date

# Merge returns with region and interest rates
merged = returns.merge(tickers.rename(columns = {'symbol':'ticker'})[["ticker", "region"]], on=['ticker'], how='left')
merged = merged.merge(rates, on=['date', 'region'], how='left')



# Compute metrics by asset then aggregate by region ---------------------------
def agg_asset(g):
  rets = g['return'].replace([np.inf,-np.inf], np.nan).dropna()
  mean_ret = rets.mean()
  alpha = (rets - g['interest_rate']).mean()
  vol = rets.std(ddof=1) * np.sqrt(252) if len(rets) > 1 else np.nan
  sk = rets.skew() if len(rets) > 2 else np.nan
  kt = rets.kurtosis() if len(rets) > 2 else np.nan
  return pd.Series({'mean': mean_ret, 'alpha': alpha, 'volatility': vol, 'skewness': sk, 'kurtosis': kt})

asset_stats = merged.groupby(['ticker', 'region']).apply(agg_asset).reset_index()

region_stats = asset_stats.groupby('region').agg(
  mean=('mean','mean'),
  alpha=('alpha','mean'),
  volatility=('volatility','mean'),
  skewness=('skewness','mean'),
  kurtosis=('kurtosis','mean'),
  assets=('ticker','count')
).reset_index().sort_values('assets', ascending=False)

# Write CSV with the data
region_stats.to_csv(DATA_DIR + "/mean_metrics.csv", sep=';', decimal=',', index=False)



# Number of asset per country and per year ------------------------------------
merged['year'] = pd.to_datetime(merged['date']).dt.year
assets_per_year_region = (
    merged.groupby(['year', 'region'])['ticker']
    .nunique()
    .reset_index(name='asset_count')
)
assets_per_year_region = assets_per_year_region.pivot(index='year', columns='region', values='asset_count')

# Write CSV with the data
assets_per_year_region.to_csv(DATA_DIR + "/assets_per_year_region.csv", sep=';', decimal=',')
