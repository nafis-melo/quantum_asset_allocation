# Libraries -------------------------------------------------------------------
import pandas as pd
import numpy as np
import random
import datetime



# Paths -----------------------------------------------------------------------
DATA_DIR = "0___data"



# Input parameters ------------------------------------------------------------
n_assets = 4
n_window = 5 * 252
n_scenarios_per_region_test = 10000
n_scenarios_train = 100000



# Load data -------------------------------------------------------------------
# Tickers
tickers = pd.read_parquet(DATA_DIR + "/tickers.parquet")

# Interest Rates
rates = pd.read_parquet(DATA_DIR + "/data/interest_rates.parquet")
rates['date'] = pd.to_datetime(rates['date']).dt.date

# Returns
returns = pd.read_parquet(DATA_DIR + "/data/returns.parquet")
returns['date'] = pd.to_datetime(returns['date']).dt.date
# Pivot to wide format
returns = returns.pivot(index="date", columns="ticker", values="return").sort_index()
# Fill missing with 0
returns[returns.isna()] = 0.0
# Pad with zeros on top
returns = pd.concat([pd.DataFrame(0.0, index = pd.date_range(start='1900-01-01', periods=n_window).date, columns=returns.columns), returns])
# Order by date
returns = returns.sort_index()



# Empty datasets --------------------------------------------------------------
n_regions = tickers[tickers["symbol"].isin(returns.columns)]["region"].nunique()
n_scenarios_test = n_scenarios_per_region_test * n_regions
n_window_test_max = returns[returns.index >= datetime.date(2015, 1, 1)].shape[0]
X_train = np.zeros((n_scenarios_train, n_assets, n_window), dtype=float)
Y_train = np.zeros((n_scenarios_train, n_assets), dtype=float)
X_test = np.zeros((n_scenarios_test, n_assets + 1, n_window), dtype=float)
Y_test = np.zeros((n_scenarios_test, n_assets + 1, n_window_test_max), dtype=float)



# Train set -------------------------------------------------------------------
returns_train = returns[returns.index < datetime.date(2015, 1, 1)]
# Remove all zero columns
returns_train = returns_train.loc[:, ~(returns_train == 0).all(axis=0)]

# Regions, number of scenarios per region and number of assets per region is defined by availability criteria
distribution_data = pd.DataFrame(np.sum(1*(returns_train != 0), axis = 0)).merge(tickers[["symbol", "region"]], left_index=True, right_on=['symbol'], how='left')
distribution_data = distribution_data[["region", 0]].groupby("region").sum().reset_index()
distribution_data[0] = np.round(n_scenarios_train * distribution_data[0] / np.sum(distribution_data[0])).astype(int)

i = 0
for region in distribution_data["region"]:
  total_assets = tickers[tickers["region"] == region]
  total_assets = total_assets[total_assets["symbol"].isin(returns_train.columns)]["symbol"].tolist()
  for simulation in range(distribution_data[distribution_data["region"] == region][0].values[0]):
    # loop until successful sample
    success = False
    while not success:
      # Sample assets
      assets = random.sample(total_assets, n_assets)
      
      # Filter the assets
      returns_temp = returns_train[assets].values
      
      # compute row products, select good indices (rows with no zeros)
      row_prods = np.prod(returns_temp, axis=1)
      good_idx = np.where(row_prods != 0)[0]
      
      # Filter a minimum of good_idx
      if len(good_idx) < 3:
        continue

      # Sample dates
      stop_date = random.randint(good_idx.min(), good_idx.max() - 1)
      start_date = np.max([good_idx.min(), stop_date - n_window + 1])
      end_date = random.randint(stop_date + 1, good_idx.max())
  
      # assign
      X_train[i, :, 0:(stop_date - start_date + 1)] = returns_temp[start_date:(stop_date + 1), :].T
      Y_train[i, :] = returns_temp[(stop_date + 1):(end_date + 1), :].mean(axis=0)
      i += 1
      success = True
      print("Training: " + str(i))

# Save the files
np.save(DATA_DIR + "/X_train.npy", X_train)
np.save(DATA_DIR + "/Y_train.npy", Y_train)
del(X_train)
del(Y_train)



# Test set --------------------------------------------------------------------
# Test Data
returns_test = returns
# Index of the ending of the training set
test_index = returns_test.index.get_loc(datetime.date(2015, 1, 1))
# Remove all zero columns, zeros are in the test set
returns_test = returns_test.loc[:, ~(returns_test.loc[returns_test.index > datetime.date(2015, 1, 1),:] == 0).all(axis=0)]

regions = []
i = 0
for region in distribution_data["region"]:
  # Get the assets for the region
  total_assets = tickers[tickers["region"] == region]
  total_assets = total_assets[total_assets["symbol"].isin(returns_test.columns)]["symbol"].tolist()
  # Add the interest rate from the country to the wide dataframe
  returns_country = returns_test.loc[:,total_assets].merge(rates[rates["region"] == region][["date", "interest_rate"]], right_on=['date'], left_index=True, how='left')
  returns_country[returns_country.isna()] = 0.0
  returns_country = returns_country.sort_values(by='date')
  for simulation in range(n_scenarios_per_region_test):
    # loop until successful sample
    success = False
    while not success:
      # sample assets
      assets = random.sample(total_assets, n_assets)
      
      # Filter the assets
      returns_temp = returns_country[assets + ["interest_rate"]].values

      # compute row products, select good indices (rows with no zeros)
      row_prods = np.prod(returns_temp, axis=1)
      good_idx = np.where(row_prods != 0)[0]
      
      # Filter a minimum of good_idx
      if len(good_idx) < 3:
        continue
      # Check if the assets have data after january 2015
      if good_idx.max() <= test_index:
        continue

      # Sample dates
      stop_date = random.randint(np.max([test_index, good_idx.min()]), good_idx.max() - 1)
      start_date = np.max([good_idx.min(), stop_date - n_window + 1])
      end_date = random.randint(stop_date + 1, good_idx.max())
      
      # Save generated scenario
      X_test[i, :, 0:(stop_date - start_date + 1)] = returns_temp[start_date:(stop_date + 1), :].T
      Y_test[i, :, 0:(end_date - stop_date)] = returns_temp[(stop_date + 1):(end_date + 1), :].T
      regions = regions + [region]
      i += 1
      success = True
      print("Test: " + str(i))

# Save the files
np.save(DATA_DIR + "/X_test.npy", X_test)
np.save(DATA_DIR + "/Y_test.npy", Y_test)
np.save(DATA_DIR + "/regions.npy", regions)