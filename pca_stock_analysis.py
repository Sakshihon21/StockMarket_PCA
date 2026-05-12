import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
import warnings

# Suppress minor warnings for a cleaner output
warnings.filterwarnings('ignore')

def create_synthetic_market_data(filename="stock_data.csv"):
    """
    Generates synthetic stock data for 100 companies over 5 years
    to simulate a high-dimensional financial dataset.
    Has hidden factors so PCA can find actual patterns! 
    """
    # Set seed for reproducibility
    np.random.seed(42)
    
    # 5 years of daily trading data is roughly 1250 days
    days = 1250
    dates = pd.date_range(start="2019-01-01", periods=days, freq="B")
    
    # Create 3 hidden market/sector trends (so PCA components will capture these)
    # Using random walk to simulate price movements
    trend_tech = np.cumsum(np.random.normal(0, 0.012, days))
    trend_health = np.cumsum(np.random.normal(0, 0.008, days))
    trend_finance = np.cumsum(np.random.normal(0, 0.010, days))
    
    data = {}
    
    # Generate 100 companies
    for i in range(1, 101):
        # Assign company to one of 3 hidden sectors
        sector = np.random.choice(['Tech', 'Health', 'Finance'])
        
        # Base price around $50
        base_price = 50 
        
        # Idiosyncratic noise (company specific movement)
        noise = np.cumsum(np.random.normal(0, 0.005, days))
        
        if sector == 'Tech':
            price = base_price + (trend_tech * base_price) + (noise * 15)
        elif sector == 'Health':
            price = base_price + (trend_health * base_price) + (noise * 15)
        else:
            price = base_price + (trend_finance * base_price) + (noise * 15)
            
        # Ensure prices don't drop below $1
        price = np.clip(price, 1.0, None)
        
        data[f'Stock_{i:03d}'] = price

    df = pd.DataFrame(data, index=dates)
    df.to_csv(filename)
    print(f"Generated synthetic market data with shape {df.shape}")

if __name__ == "__main__":
    
    data_file = "stock_data.csv"
    if not os.path.exists(data_file):
        print("Dataset not found, generating new one...")
        create_synthetic_market_data(data_file)
        
    print("\n--- 1. Loading and Preprocessing Data ---")
    # Load dataset
    df = pd.read_csv(data_file, index_col=0, parse_dates=True)
    
    # We analyze Daily Returns instead of raw prices to handle non-stationarity
    returns = df.pct_change().dropna()
    print("Calculated daily returns.")
    
    # We transpose the data: Rows=Stocks (100), Cols=Days (1249)
    # Our goal is to cluster *companies*, so companies are the samples.
    X = returns.T
    
    # Standardize the features (zero mean, unit variance)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"Standardized data. Shape: {X_scaled.shape} (Companies x Days)")
    
    print("\n--- 2. Applying PCA ---")
    # Apply PCA to reduce features to top 3 components
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)
    
    # Analysis of explained variance
    exp_var = pca.explained_variance_ratio_ * 100
    print(f"Variance explained by PC1: {exp_var[0]:.2f}%")
    print(f"Variance explained by PC2: {exp_var[1]:.2f}%")
    print(f"Variance explained by PC3: {exp_var[2]:.2f}%")
    print(f"Total variance explained by top 3 components: {sum(exp_var):.2f}%")
    
    # Save Scree Plot
    plt.figure(figsize=(8, 5))
    plt.bar(['PC1', 'PC2', 'PC3'], exp_var, color=['cornflowerblue', 'salmon', 'lightgreen'])
    plt.ylabel('Percentage of Explained Variance')
    plt.title('Scree Plot - Explained Variance per Component')
    for i, v in enumerate(exp_var):
        plt.text(i, v + 0.5, f"{v:.1f}%", ha='center')
    plt.tight_layout()
    plt.savefig('scree_plot.png')
    plt.close()
    
    print("\n--- 3. Identifying Patterns and Clustering ---")
    # Identify patterns by clustering the reduced features
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    cluster_labels = kmeans.fit_predict(X_pca)
    
    # Create a dataframe for the final results
    results_df = pd.DataFrame({
        'Company': X.index,
        'PC1': X_pca[:, 0],
        'PC2': X_pca[:, 1],
        'PC3': X_pca[:, 2],
        'Cluster': cluster_labels
    })
    
    print("Found clusters using KMeans on the reduced PCA features.")
    
    print("\n--- 4. Visualizing Trends ---")
    # Visualize 2D PCA Space
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(results_df['PC1'], results_df['PC2'], 
                          c=results_df['Cluster'], cmap='viridis', s=50, alpha=0.8)
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('2D PCA Projection of Stocks')
    plt.colorbar(scatter, label='Cluster Identifier')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('pca_2d_plot.png')
    plt.close()
    
    # Visualize 3D PCA Space
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    scatter3d = ax.scatter(results_df['PC1'], results_df['PC2'], results_df['PC3'], 
                           c=results_df['Cluster'], cmap='viridis', s=50, alpha=0.8)
    ax.set_xlabel('Principal Component 1')
    ax.set_ylabel('Principal Component 2')
    ax.set_zlabel('Principal Component 3')
    ax.set_title('3D PCA Projection of Stocks')
    plt.colorbar(scatter3d, label='Cluster Identifier')
    plt.tight_layout()
    plt.savefig('pca_3d_plot.png')
    plt.close()
    
    # Export results to CSV
    results_df.to_csv("pca_analysis_results.csv", index=False)
    
    print("\nProject Analysis Complete!")
    print("The following output files have been generated:")
    print(" - stock_data.csv (The dataset used)")
    print(" - scree_plot.png (Bar chart showing explained variance)")
    print(" - pca_2d_plot.png (Clusters visualized in 2D space)")
    print(" - pca_3d_plot.png (Clusters visualized in 3D space)")
    print(" - pca_analysis_results.csv (Final company scores and clusters)")
