import './style.css';

document.addEventListener('DOMContentLoaded', () => {
  const loadingEl = document.getElementById('loading');
  const dashboardEl = document.getElementById('dashboard');
  const varianceStatsEl = document.getElementById('variance-stats');

  // Define cluster colors manually matching CSS vars
  const clusterColors = ['#ff3366', '#20d8ba', '#8833ff'];

  // Plotly layout template for dark mode
  const darkLayout = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: {
      family: 'Inter, sans-serif',
      color: '#e2e8f0'
    },
    margin: { t: 20, r: 20, l: 40, b: 40 },
    xaxis: { gridcolor: 'rgba(255,255,255,0.1)', zerolinecolor: 'rgba(255,255,255,0.2)' },
    yaxis: { gridcolor: 'rgba(255,255,255,0.1)', zerolinecolor: 'rgba(255,255,255,0.2)' }
  };

  fetch('http://localhost:8001/api/pca-data')
    .then(response => response.json())
    .then(payload => {
      loadingEl.classList.add('hidden');
      dashboardEl.classList.remove('hidden');
      
      const { variance_explained, data } = payload;
      
      // Render Variance Stats
      varianceStatsEl.innerHTML = `
        <div class="stat-item">
          <span class="stat-value">${variance_explained.PC1.toFixed(1)}%</span>
          <span class="stat-label">PC 1</span>
        </div>
        <div class="stat-item">
          <span class="stat-value">${variance_explained.PC2.toFixed(1)}%</span>
          <span class="stat-label">PC 2</span>
        </div>
        <div class="stat-item">
          <span class="stat-value">${variance_explained.PC3.toFixed(1)}%</span>
          <span class="stat-label">PC 3</span>
        </div>
         <div class="stat-item" style="border-color: #3b82f6;">
          <span class="stat-value">${(variance_explained.PC1 + variance_explained.PC2 + variance_explained.PC3).toFixed(1)}%</span>
          <span class="stat-label">Total Explained</span>
        </div>
      `;

      // Structure data for plotting
      const pc1 = data.map(d => d.PC1);
      const pc2 = data.map(d => d.PC2);
      const pc3 = data.map(d => d.PC3);
      const labels = data.map(d => d.Company);
      const colors = data.map(d => clusterColors[d.Cluster]);

      // 2D Plot
      const trace2d = {
        x: pc1,
        y: pc2,
        mode: 'markers',
        type: 'scatter',
        text: labels,
        marker: {
          size: 10,
          color: colors,
          line: {
            color: 'rgba(255, 255, 255, 0.4)',
            width: 1
          },
          opacity: 0.8
        }
      };

      const layout2d = {
        ...darkLayout,
        xaxis: { ...darkLayout.xaxis, title: 'Principal Component 1' },
        yaxis: { ...darkLayout.yaxis, title: 'Principal Component 2' },
      };

      Plotly.newPlot('plot-2d', [trace2d], layout2d, {responsive: true});

      // 3D Plot
      const trace3d = {
        x: pc1,
        y: pc2,
        z: pc3,
        mode: 'markers',
        type: 'scatter3d',
        text: labels,
        marker: {
          size: 6,
          color: colors,
          line: {
            color: 'rgba(255, 255, 255, 0.2)',
            width: 0.5
          },
          opacity: 0.9
        }
      };

      const layout3d = {
        ...darkLayout,
        scene: {
          xaxis: { title: 'PC 1', backgroundcolor: "rgba(0,0,0,0)", gridcolor: "rgba(255,255,255,0.1)", showbackground: false},
          yaxis: { title: 'PC 2', backgroundcolor: "rgba(0,0,0,0)", gridcolor: "rgba(255,255,255,0.1)", showbackground: false},
          zaxis: { title: 'PC 3', backgroundcolor: "rgba(0,0,0,0)", gridcolor: "rgba(255,255,255,0.1)", showbackground: false},
          camera: {
            eye: {x: 1.5, y: 1.5, z: 1.2}
          }
        },
        margin: { l: 0, r: 0, b: 0, t: 0 }
      };

      Plotly.newPlot('plot-3d', [trace3d], layout3d, {responsive: true});

    })
    .catch(err => {
      console.error(err);
      loadingEl.innerHTML = `
        <div style="color: #ff3366; text-align: center;">
          <h2>Connection Error</h2>
          <p>Failed to connect to the backend API.<br>Make sure the FastAPI server is running on http://localhost:8001</p>
        </div>
      `;
    });
});
