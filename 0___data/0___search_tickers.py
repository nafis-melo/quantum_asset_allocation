# Libraries -------------------------------------------------------------------
import pandas as pd
import requests
import json
import itertools
from io import StringIO



# Path ------------------------------------------------------------------------
TICKERS_PATH = "0___data/tickers.parquet"



# Load tickers ----------------------------------------------------------------
tickers = pd.read_parquet(TICKERS_PATH)



# API Token -------------------------------------------------------------------
url = "https://www.alphavantage.co/query"
with open("0___data/config.json", 'r', encoding='utf-8') as file:
  cfg = file.read()
data = json.loads(cfg)
api_key = data.get("ALPHAVANTAGE_API_KEY")



# Random tickers --------------------------------------------------------------
chars = [""] + [str(i) for i in range(1,10)] + ["-"] + [c for c in list('abcdefghijklmnopqrstuvwxyz')]
list_ticker = {"".join(combo) for combo in itertools.product(chars, repeat=3)}
list_ticker = sorted(list_ticker)



# Listed and Unlisted tickers -------------------------------------------------
listing_active = pd.read_csv(StringIO(requests.get(url, params = {"function": "LISTING_STATUS", "state": 'active', "apikey": api_key}).text))
listing_delisted = pd.read_csv(StringIO(requests.get(url, params = {"function": "LISTING_STATUS", "state": 'delisted', "apikey": api_key}).text))
listing = pd.concat([listing_active, listing_delisted], ignore_index=True)["symbol"].to_list()
list_ticker = listing + list_ticker



# Search tickers --------------------------------------------------------------
for prefix in list_ticker:
  url = "https://www.alphavantage.co/query"
  params = {"function": "SYMBOL_SEARCH", "keywords": prefix, "datatype": "csv", "apikey": api_key}
  r = requests.get(url, params=params)
  df = pd.read_csv(StringIO(r.text))
  # ensure expected columns
  cols = [c for c in ["symbol", "name", "type", "region", "marketOpen", "marketClose", "timezone", "currency"] if c in df.columns]
  new_df = df[cols]
  if not new_df.empty:
    before = len(tickers)
    combined = pd.concat([tickers, new_df], ignore_index=True, sort=False).drop_duplicates(subset=['symbol']).reset_index(drop=True)
    after = len(combined)
    if after > before:
      tickers = combined
      tickers.to_parquet(TICKERS_PATH, index=False)
      print(f"Found new tickers; total={after}")



# Adjustments -----------------------------------------------------------------
# Remove where region is null
tickers = tickers[tickers["region"] != ""]
# Change the names
tickers.loc[tickers['region'] == 'Paris', 'region'] = 'France'
tickers.loc[tickers['region'].isin(['Shanghai','Shenzhen']), 'region'] = 'China'
tickers.loc[tickers['region'] == 'Lisbon', 'region'] = 'Portugal'
tickers.loc[tickers['region'] == 'India/Bombay', 'region'] = 'India'
tickers.loc[tickers['region'] == 'Brussels', 'region'] = 'Belgium'
tickers.loc[tickers['region'].isin(['XETRA','Frankfurt']), 'region'] = 'Germany'
tickers.loc[tickers['region'] == 'Brazil/Sao Paolo', 'region'] = 'Brazil'
tickers.loc[tickers['region'] == 'Amsterdam', 'region'] = 'Netherlands'
tickers.loc[tickers['region'].isin(['Toronto','Toronto Venture']), 'region'] = 'Canada'



# Save outputs ----------------------------------------------------------------
tickers.to_parquet(TICKERS_PATH, index=False)
