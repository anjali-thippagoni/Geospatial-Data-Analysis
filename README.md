# Geospatial Data Analysis for Business Expansion and Market Opportunity Detection

A premium, data-driven geospatial intelligence platform built using Python and Streamlit to help retail and service businesses identify optimal locations for opening new branches. The system processes location-based customer demand, regional sales metrics, and existing retail presence to reveal untapped market opportunities.

---

## 🚀 Key Features

- **Ingestion & Data Cleansing:** Auto-detects and removes invalid geospatial coordinates (Latitude/Longitude boundaries) and imputes missing sales/customer records using group-wise city medians.
- **Supply-Demand Gap Analytics:** Computes a custom coordinate-based **Opportunity Score** for underserved zones, factoring in customer density, competitor density, and self-cannibalization.
- **Interactive Multi-Layer GIS Maps:** Embeds dynamic Folium map interfaces showing:
  - Customer density gradients (Heatmap layer).
  - Existing branches (Blue pins) and competitor locations (Red pins).
  - Top 5 Recommended expansion sites (Green stars) with full metric tooltips.
- **Machine Learning Hotspots:** Toggleable K-Means and DBSCAN density-based spatial clustering to group customers and isolate demographic clusters.
- **Automated Reporting:** Generates professional, downloadable business intelligence reports in Markdown and CSS-styled HTML.

---

## 🛠️ Technology Stack

- **Framework:** Streamlit (Dashboard interface)
- **Geospatial Processing:** GeoPandas, Shapely, PyProj, PyOgrio
- **Data Science / ML:** Pandas, NumPy, Scikit-learn (K-Means & DBSCAN)
- **Interactive Visualizations:** Plotly Express, Folium, Streamlit-Folium
- **Report Generation:** Python-Markdown

---

## 🗃️ Code Structure

```text
├── data/
│   └── geospatial_sales_data.csv    # Main CSV dataset (auto-generated if missing)
├── src/
│   ├── data_processor.py            # Ingestion, validation, cleaning, and statistics
│   ├── analyzer.py                  # K-Means, DBSCAN, and Supply-Demand Gap engines
│   └── report_generator.py          # Markdown/HTML report compilation
├── tests/
│   └── test_geospatial.py           # Automated unit tests for pipeline verification
├── app.py                           # Core Streamlit dashboard entry point
├── generate_data.py                 # Synthetic data generator script
├── requirements.txt                 # List of python package requirements
└── README.md                        # Documentation (This file)
```

---

## 📐 Mathematical Model: Supply-Demand Gap Score

For any candidate market location $i$ (where we currently have `No Store`), the **Opportunity Score** is computed as:

$$\text{Opportunity Score}_i = \frac{\text{Sales Volume (scaled)} \times \text{Customer Count (scaled)}}{1.0 + (\text{Company Stores nearby} \times 2.0) + (\text{Competitor Stores nearby} \times 0.8)}$$

Where:
- **Sales Volume (scaled)** = $\text{Local Sales Potential} \div 1000$
- **Customer Count (scaled)** = $\text{Local Customer Density} \div 100$
- **Nearby Stores** are calculated by running a vectorized **Haversine Distance Query** from location $i$ to all active nodes within a user-defined search radius $R$ (e.g., $25\text{ km}$).
- We apply a high penalty ($2.0$) to existing company stores to prevent **self-cannibalization** of sales, and a moderate penalty ($0.8$) to competitor stores to account for market share dilution.

---

## ⚙️ Installation & Running the Dashboard

### 1. Prerequisites
Ensure you have **Python 3.10+** (specifically tested up to Python 3.14.5) and `pip` installed.

### 2. Setup the Workspace
Clone or download the project files into your workspace directory.

### 3. Install Dependencies
Install all required libraries using `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Run the Automated Tests
Verify that all mathematical models, distance metrics, and reporting engines are operating correctly:
```bash
python -m unittest discover -s tests
```

### 5. Launch the Streamlit Dashboard
Start the local development server:
```bash
streamlit run app.py
```
This command will open the dashboard in your default web browser (typically at `http://localhost:8501`).

---

## 📊 Dashboard Views

1. **Performance Dashboard Tab:**
   - Premium dark KPI cards outlining served sales, customer count, store counts, and candidate counts.
   - Interactive Plotly charts depicting regional sales distributions, store market shares, and sales-customer scatter plots.
2. **Geospatial Intelligence Map Tab:**
   - Multi-layer map with toggles. Layer controls let you isolate and show the customer heatmap, competitor networks, and top expansion opportunities.
3. **Customer Hotspot Clusters Tab:**
   - Detailed Mapbox and scatter plots showing color-coded customer clusters based on K-Means or DBSCAN algorithms. Includes aggregated profile metrics per group.
4. **Business Expansion Report Tab:**
   - Renders a markdown report in real-time. Includes buttons to download the report as `.md` or premium `.html` documents.
