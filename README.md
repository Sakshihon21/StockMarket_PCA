# Dimensionality Reduction for Stock Market Data Analysis

This project demonstrates how to apply Principal Component Analysis (PCA) to a high-dimensional financial dataset in order to extract meaningful patterns, reduce feature space, and discover underlying trends and clusters among companies.

## Objectives Handled
- Applying PCA to daily stock returns.
- Reducing features for 100 companies down to the top 3 principal components.
- Analyzing the variance explained by the components through a scree plot.
- Identifying and visualizing stock clusters in 2D and 3D space using KMeans.

## Setup Instructions

1. Ensure you have Python installed.
2. Install the necessary packages using:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the main analysis script:
   ```bash
   python pca_stock_analysis.py
   ```

## Output Overview
Running the script generates dummy data simulating 100 stocks over 5 years (1250 days) with embedded market trends so that PCA genuinely works. It outputs:
- `stock_data.csv`: The dataset used.
- `scree_plot.png`: Explains variance ratio captured by top 3 components.
- `pca_2d_plot.png`: Shows groups of similar stocks mapped on 2D factors.
- `pca_3d_plot.png`: 3D visual mapping of the clusters.
- `pca_analysis_results.csv`: Table containing the reduced data and cluster assignments.
