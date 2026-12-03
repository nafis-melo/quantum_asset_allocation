# Libraries -------------------------------------------------------------------
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import riskfolio as rp
from scipy.optimize import minimize
from statsmodels.stats.correlation_tools import cov_nearest



# Paths -----------------------------------------------------------------------
DATA_DIR = "asset_allocation/0___data"
OUT_DIR = "asset_allocation/2___comparisons"



# Load data -------------------------------------------------------------------
regions = np.load(DATA_DIR + "/regions.npy")
X = np.load(DATA_DIR + "/X_test.npy")
Y = np.load(DATA_DIR + "/Y_test.npy")
qnn_test_2 = np.load(DATA_DIR + "/qnn_test_2_layers.npy")
qnn_test_5 = np.load(DATA_DIR + "/qnn_test_5_layers.npy")
qnn_test_10 = np.load(DATA_DIR + "/qnn_test_10_layers.npy")
N_ASSETS = qnn_test_2.shape[1]



# Simulate all portfolios -----------------------------------------------------
metrics_list = []
portfolio_names = [
    "equal_weights",
    "minimum_variance",
    "maximum_return",
    "risk_parity",
    "inverse_volatility",
    "hierarchical_risk_parity",
    "maximum_sharpe",
    "qnn_2",
    "qnn_5",
    "qnn_10"
]

portfolio_distance_2 = np.zeros(len(portfolio_names))
portfolio_distance_5 = np.zeros(len(portfolio_names))
portfolio_distance_10 = np.zeros(len(portfolio_names))

for i in range(0, X.shape[0]):
    
    print(f"Processando amostra: {i} de {X.shape[0]}")

    region_ = regions[i]
    # Available Length
    L = np.any(X[i, :N_ASSETS] != 0, axis = 0)
    hist_returns = X[i, :N_ASSETS][:,L].T
    # Available Length
    L = np.any(Y[i, :N_ASSETS] != 0, axis = 0)
    future_returns = Y[i, :N_ASSETS][:,L].T
    future_rf = Y[i, -1][L]

    # Covariance matrix calculation for future returns
    cov_matrix = cov_nearest(np.cov(future_returns, rowvar=False))

    ret_in = hist_returns
    ret_out = future_returns
    mean_ret = np.mean(ret_in, axis=0)
    historical_rf_rate = np.mean(X[i, -1, :])

    # 1. Equal Weights (Pesos Iguais)
    ew = np.full((N_ASSETS, 1), 1 / N_ASSETS, dtype=float)

    # --- Configuração do Riskfolio ---
    port = rp.Portfolio(returns=pd.DataFrame(ret_in, columns=[f"Asset_{j}" for j in range(N_ASSETS)]))
    port.assets_stats(method_mu="hist", method_cov="hist")
    port.cov = cov_nearest(port.cov)

    # 2. Minimum Variance
    mv = np.asarray(port.optimization(model="Classic", rm="MV", obj="MinRisk", hist=True, rf=0).values).reshape(-1, 1)

    # 3. Maximum Return
    mr = np.zeros((N_ASSETS, 1), dtype=float)
    mr[np.argmax(mean_ret)] = 1.0

    # 4. Risk Parity
    rp_weights = np.asarray(port.rp_optimization(model="Classic", rm="MV", hist=True, rf=0, b=None).values).reshape(-1, 1)

    # 5. Inverse Volatility
    stds = np.std(ret_in, axis=0, ddof=1)
    stds = np.where(stds == 0, 1e-12, stds)
    inv_vol = (1 / stds).reshape(-1, 1)
    inv_vol = inv_vol / np.sum(inv_vol)

    # 6. Hierarchical Risk Parity
    port_hc = rp.HCPortfolio(returns=pd.DataFrame(ret_in, columns=[f"Asset_{j}" for j in range(N_ASSETS)]))
    weights = port_hc.optimization(model="HRP", rm="MV", rf=0)
    hrp = np.asarray(weights.values).reshape(-1, 1)

    # 7. Maximum Sharpe (Com tratamento para Sharpe negativo via fallback do SciPy)
    try:
        ms = np.asarray(port.optimization(model="Classic", rm="MV", obj="Sharpe", hist=True, rf=historical_rf_rate).values).reshape(-1, 1)
    except:
        def neg_sharpe(w):
            p_ret = np.sum(mean_ret * w)
            p_vol = np.sqrt(np.maximum(1e-12, w.T @ port.cov @ w))
            return -((p_ret - historical_rf_rate) / p_vol)
        
        res = minimize(
            neg_sharpe, 
            np.full(N_ASSETS, 1 / N_ASSETS), 
            method='SLSQP', 
            bounds=[(0.0, 1.0)] * N_ASSETS, 
            constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        )
        ms = res.x.reshape(-1, 1)

    # 8. QNN (Modelo Quântico)
    qnn_2 = qnn_test_2[i].reshape(-1, 1)
    qnn_5 = qnn_test_5[i].reshape(-1, 1)
    qnn_10 = qnn_test_10[i].reshape(-1, 1)

    # Combine all portfolios into a single matrix
    portfolios = np.hstack([ew, mv, mr, rp_weights, inv_vol, hrp, ms, qnn_2, qnn_5, qnn_10])

    # Distance between the portfolios
    portfolio_distance_2 += np.sum(np.abs(portfolios - qnn_2), axis=0)
    portfolio_distance_5 += np.sum(np.abs(portfolios - qnn_5), axis=0)
    portfolio_distance_10 += np.sum(np.abs(portfolios - qnn_10), axis=0)

    # Compute the metrics of the portfolios
    port_return = ret_out @ portfolios
    mean_return_calc = np.mean(port_return, axis=0)
    mean_alpha_calc = np.mean(port_return - future_rf[:, None], axis=0)
    volatility_calc = np.sqrt(np.diag(portfolios.T @ cov_matrix @ portfolios))
    sharpe_calc = np.divide(
        mean_alpha_calc,
        volatility_calc,
        out=np.zeros_like(mean_alpha_calc),
        where=volatility_calc > 0,
    )

    for j, model in enumerate(portfolio_names):
        metrics_list.append(
            {
                "portfolio": i,
                "region": region_,
                "model": model,
                "mean_return": float(mean_return_calc[j]),
                "mean_alpha": float(mean_alpha_calc[j]),
                "volatility": float(volatility_calc[j]),
                "sharpe": float(sharpe_calc[j]),
            }
        )

# Criando DataFrame Final e salvando
metrics = pd.DataFrame(metrics_list)
model_map = {
  "equal_weights": "Pesos Iguais",
  "minimum_variance": "Mínima Variancia",
  "maximum_return": "Máximo Retorno",
  "risk_parity": "Paridade de Risco",
  "inverse_volatility": "Inverso da Volatilidade",
  "hierarchical_risk_parity": "Paridade de Risco Hierárquica",
  "maximum_sharpe": "Máximo Sharpe",
  "qnn_2": "Rede Neural Quântica - 2 Layers",
  "qnn_5": "Rede Neural Quântica - 5 Layers",
  "qnn_10": "Rede Neural Quântica - 10 Layers",
}
metrics["model"] = metrics["model"].map(model_map)
metrics.to_csv(OUT_DIR + "/metrics.csv", sep=";", decimal=".", index=False)



# Similaridade com outros portfolios ------------------------------------------
nomes_estrategias = [
  "Pesos Iguais",
  "Mínima Variância",
  "Máximo Retorno",
  "Paridade de Risco",
  "Inverso da Volatilidade",
  "Paridade de Risco Hierárquica",
  "Máximo Sharpe",
]

# 2 layers
port_dist_filtered = portfolio_distance_2[:len(nomes_estrategias)]
df_plot = pd.DataFrame({
  "Estrategia": nomes_estrategias,
  "Distancia": port_dist_filtered / max(1, len(np.unique(metrics["portfolio"]))),
})
df_plot = df_plot.sort_values(by="Distancia", ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(data=df_plot, x="Distancia", y="Estrategia", color="steelblue")
plt.title("Distância entre os Modelos Clássicos e o Modelo de RNQ com 2 Layers")
plt.xlabel("Distância Média")
plt.ylabel("")
plt.yticks(fontsize=11)
plt.tight_layout()
plt.show()

# 5 layers
port_dist_filtered = portfolio_distance_5[:len(nomes_estrategias)]
df_plot = pd.DataFrame({
  "Estrategia": nomes_estrategias,
  "Distancia": port_dist_filtered / max(1, len(np.unique(metrics["portfolio"]))),
})
df_plot = df_plot.sort_values(by="Distancia", ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(data=df_plot, x="Distancia", y="Estrategia", color="steelblue")
plt.title("Distância entre os Modelos Clássicos e o Modelo de RNQ com 5 Layers")
plt.xlabel("Distância Média")
plt.ylabel("")
plt.yticks(fontsize=11)
plt.tight_layout()
plt.show()

# 10 layers
port_dist_filtered = portfolio_distance_10[:len(nomes_estrategias)]
df_plot = pd.DataFrame({
  "Estrategia": nomes_estrategias,
  "Distancia": port_dist_filtered / max(1, len(np.unique(metrics["portfolio"]))),
})
df_plot = df_plot.sort_values(by="Distancia", ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(data=df_plot, x="Distancia", y="Estrategia", color="steelblue")
plt.title("Distância entre os Modelos Clássicos e o Modelo de RNQ com 10 Layers")
plt.xlabel("Distância Média")
plt.ylabel("")
plt.yticks(fontsize=11)
plt.tight_layout()
plt.show()



# Tabela com a performance por pais -------------------------------------------
metrics = pd.read_csv(OUT_DIR + "/metrics.csv", sep=";", decimal=".")

for r in sorted(metrics["region"].dropna().unique()):
    print(f"\n--- {r} ---")
    tables_dict = {}
    for regime_name, sub_df in [("Regime Geral", metrics[(metrics["region"] == r)])]:
        piv = sub_df.pivot_table(index='portfolio', columns='model', values='mean_return', aggfunc='first')
        models = piv.columns.tolist()
        mat = pd.DataFrame(np.nan, index=models, columns=models)
        for m1 in models:
            for m2 in models:
                if m1 != m2:
                    common = piv[[m1, m2]].dropna()
                    if not common.empty: mat.loc[m1, m2] = (common[m1] >= common[m2]).mean()
        sorted_m = mat.mean(axis=1).sort_values(ascending=False).index.tolist()
        for _ in range(len(sorted_m)):
            for i in range(len(sorted_m) - 1):
                if mat.loc[sorted_m[i], sorted_m[i+1]] < 0.5:
                    sorted_m[i], sorted_m[i+1] = sorted_m[i+1], sorted_m[i]
        tables_dict[regime_name] = [f"{m} ({mat.loc[m, sorted_m[idx+1]] * 100:.2f}%)" if idx < len(sorted_m) - 1 else f"{m} (-)" for idx, m in enumerate(sorted_m)]
    
    print(pd.DataFrame(tables_dict))