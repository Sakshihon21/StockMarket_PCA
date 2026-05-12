from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

app = FastAPI()

# Allow CORS for the frontend Vite application
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

def create_synthetic_market_data(filename="stock_data.csv"):
    np.random.seed(42)
    days = 1250
    dates = pd.date_range(start="2019-01-01", periods=days, freq="B")
    
    trend_tech = np.cumsum(np.random.normal(0, 0.012, days))
    trend_health = np.cumsum(np.random.normal(0, 0.008, days))
    trend_finance = np.cumsum(np.random.normal(0, 0.010, days))
    
    data = {}
    for i in range(1, 101):
        sector = np.random.choice(['Tech', 'Health', 'Finance'])
        base_price = 50 
        noise = np.cumsum(np.random.normal(0, 0.005, days))
        
        if sector == 'Tech':
            price = base_price + (trend_tech * base_price) + (noise * 15)
        elif sector == 'Health':
            price = base_price + (trend_health * base_price) + (noise * 15)
        else:
            price = base_price + (trend_finance * base_price) + (noise * 15)
            
        price = np.clip(price, 1.0, None)
        data[f'Stock_{i:03d}'] = price

    df = pd.DataFrame(data, index=dates)
    df.to_csv(filename)
    return df

@app.get("/api/pca-data")
def get_pca_data():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "stock_data.csv")
    
    if not os.path.exists(data_file):
        create_synthetic_market_data(data_file)
        
    df = pd.read_csv(data_file, index_col=0, parse_dates=True)
    
    returns = df.pct_change().dropna()
    X = returns.T
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)
    exp_var = pca.explained_variance_ratio_ * 100
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    cluster_labels = kmeans.fit_predict(X_pca)
    
    results = []
    for i, company in enumerate(X.index):
        results.append({
            'Company': company,
            'PC1': float(X_pca[i, 0]),
            'PC2': float(X_pca[i, 1]),
            'PC3': float(X_pca[i, 2]),
            'Cluster': int(cluster_labels[i])
        })
        
    return {
        "variance_explained": {
            "PC1": float(exp_var[0]),
            "PC2": float(exp_var[1]),
            "PC3": float(exp_var[2]),
        },
        "data": results
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
