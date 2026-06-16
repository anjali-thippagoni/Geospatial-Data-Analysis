import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium
import os
import io

# Import project modules
from src.data_processor import DataProcessor
from src.analyzer import GeospatialAnalyzer
from src.report_generator import ReportGenerator

# 1. Page Configuration
st.set_page_config(
    page_title="Geospatial Intelligence & Expansion Platform",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Premium CSS Custom Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Global styles */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header design */
    .header-container {
        background: linear-gradient(90deg, #1e293b, #0f172a);
        padding: 30px;
        border-radius: 15px;
        margin-bottom: 25px;
        border: 1px solid #334155;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }
    .header-title {
        color: #f8fafc;
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: 5px;
        margin-bottom: 0;
    }
    
    /* Premium KPI Card */
    .kpi-container {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 22px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-container:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.15);
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        color: #38bdf8;
        margin-bottom: 5px;
        line-height: 1.1;
    }
    .kpi-value-green {
        color: #34d399;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    
    /* Section dividers */
    .section-title {
        font-size: 1.4rem;
        font-weight: 600;
        color: #1e293b;
        margin-top: 15px;
        margin-bottom: 15px;
        border-left: 4px solid #3b82f6;
        padding-left: 10px;
    }
    
    /* Table styling */
    .dataframe {
        width: 100% !important;
        border-collapse: collapse;
        margin: 15px 0;
    }
    
    /* Adjust Streamlit cards */
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 15px;
    }
</style>
""", unsafe_allow_html=True)

# 3. Data Ingestion
DATA_FILE = "data/geospatial_sales_data.csv"

if not os.path.exists(DATA_FILE):
    st.info("Synthetic dataset not found. Generating realistic geospatial dataset...")
    from generate_data import generate_geospatial_data
    generate_geospatial_data(DATA_FILE)

# Initialize data pipeline
@st.cache_data
def load_and_process_data(filepath):
    processor = DataProcessor(filepath)
    processor.clean_and_validate()
    # Also fetch GeoPandas format for reference
    processor.to_geopandas()
    return processor

try:
    processor = load_and_process_data(DATA_FILE)
    df_cleaned = processor.cleaned_data
except Exception as e:
    st.error(f"Failed to load and clean data: {e}")
    st.stop()

# 4. Sidebar - Settings & Filters
st.sidebar.image("https://images.unsplash.com/photo-1524661135-423995f22d0b?auto=format&fit=crop&w=400&q=80", use_column_width=True, caption="Geospatial Intelligence Platform")

st.sidebar.header("🔍 Filter Controls")

# Region Filter
all_regions = sorted(df_cleaned["Region"].unique())
selected_regions = st.sidebar.multiselect(
    "Regions",
    options=all_regions,
    default=all_regions
)

# Sales Range Slider
min_sales = float(df_cleaned["Sales_Volume"].min())
max_sales = float(df_cleaned["Sales_Volume"].max())
selected_sales_range = st.sidebar.slider(
    "Sales Volume ($)",
    min_value=min_sales,
    max_value=max_sales,
    value=(min_sales, max_sales),
    format="$%,.0f"
)

# Customer Density Slider
min_cust = int(df_cleaned["Customer_Count"].min())
max_cust = int(df_cleaned["Customer_Count"].max())
selected_cust_range = st.sidebar.slider(
    "Customer Count Density",
    min_value=min_cust,
    max_value=max_cust,
    value=(min_cust, max_cust)
)

# Store Presence Toggle
presence_options = sorted(df_cleaned["Store_Presence"].unique())
selected_presence = st.sidebar.multiselect(
    "Store Presence Status",
    options=presence_options,
    default=presence_options
)

# 5. Sidebar - Machine Learning & Algorithm Parameters
st.sidebar.markdown("---")
st.sidebar.header("⚙️ Analysis Parameters")

# Supply-Demand Search Radius
expansion_radius = st.sidebar.slider(
    "Demand-Supply Search Radius (km)",
    min_value=5.0,
    max_value=100.0,
    value=25.0,
    step=5.0,
    help="Radius around each point used to calculate competitor and company store density."
)

# Clustering Settings
st.sidebar.markdown("**Clustering Algorithm Settings**")
cluster_algo = st.sidebar.selectbox(
    "Select Hotspot Algorithm",
    options=["K-Means (Coordinate Clusters)", "DBSCAN (Density-Based Clusters)"]
)

if "K-Means" in cluster_algo:
    num_clusters = st.sidebar.slider("Number of Clusters (k)", min_value=3, max_value=12, value=6)
else:
    dbscan_eps = st.sidebar.slider("DBSCAN Search Radius (eps in km)", min_value=10.0, max_value=150.0, value=40.0)
    dbscan_min_samples = st.sidebar.slider("DBSCAN Min Points (min_samples)", min_value=2, max_value=15, value=5)

# Filter Data based on sidebar
filtered_df = df_cleaned[
    (df_cleaned["Region"].isin(selected_regions)) &
    (df_cleaned["Sales_Volume"] >= selected_sales_range[0]) &
    (df_cleaned["Sales_Volume"] <= selected_sales_range[1]) &
    (df_cleaned["Customer_Count"] >= selected_cust_range[0]) &
    (df_cleaned["Customer_Count"] <= selected_cust_range[1]) &
    (df_cleaned["Store_Presence"].isin(selected_presence))
].copy()

# Header banner
st.markdown("""
<div class="header-container">
    <h1 class="header-title">Geospatial Intelligence & Market Opportunity Platform</h1>
    <p class="header-subtitle">Analyze regional retail presence, cluster customer hotspots, and detect underserved expansion zones via advanced geographic supply-demand gaps.</p>
</div>
""", unsafe_allow_html=True)

# Safety check if filters return no data
if filtered_df.empty:
    st.warning("⚠️ No data matches the current filters. Please adjust the sidebar ranges or selections.")
    st.stop()

# 6. Run Core Analytics & Models on Filtered Data
analyzer = GeospatialAnalyzer(filtered_df)
# Detect opportunities
analyzer.detect_expansion_opportunities(radius_km=expansion_radius)
df_analyzed = analyzer.data

# Apply clustering
if "K-Means" in cluster_algo:
    df_analyzed = analyzer.perform_kmeans_clustering(n_clusters=num_clusters)
else:
    df_analyzed = analyzer.perform_dbscan_clustering(eps_km=dbscan_eps, min_samples=dbscan_min_samples)

# Get top recommended sites
top_expansion_sites = analyzer.get_top_expansion_locations(top_n=5)

# Calculate dynamic KPIs
served_sales = df_analyzed[df_analyzed["Store_Presence"] == "Existing Store"]["Sales_Volume"].sum()
total_customers = df_analyzed["Customer_Count"].sum()
existing_store_count = len(df_analyzed[df_analyzed["Store_Presence"] == "Existing Store"])
competitor_store_count = len(df_analyzed[df_analyzed["Store_Presence"] == "Competitor Store"])
candidate_count = len(df_analyzed[df_analyzed["Is_Candidate"] == True])

# 7. Render Layout Tabs
tab_dashboard, tab_map, tab_clusters, tab_report = st.tabs([
    "📊 Performance Dashboard", 
    "🗺️ Geospatial Intelligence Map", 
    "🔮 Customer Hotspot Clusters", 
    "📋 Business Expansion Report"
])

# ==================== TAB 1: PERFORMANCE DASHBOARD ====================
with tab_dashboard:
    # KPI metrics row (custom styling)
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-value">${served_sales:,.0f}</div>
            <div class="kpi-label">Company Network Sales</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi2:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-value">{total_customers:,}</div>
            <div class="kpi-label">Market Customer Footprint</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi3:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-value-green kpi-value">{existing_store_count} / {competitor_store_count}</div>
            <div class="kpi-label">Active / Competitor Branches</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi4:
        st.markdown(f"""
        <div class="kpi-container">
            <div class="kpi-value" style="color: #fbbf24;">{candidate_count}</div>
            <div class="kpi-label">Expansion Opportunity Sites</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Visualizations Row 1
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.markdown('<div class="section-title">Regional Sales & Stores Breakdown</div>', unsafe_allow_html=True)
        # Aggregate stats by Region
        reg_stats = df_analyzed.groupby("Region").agg(
            Sales=("Sales_Volume", "sum"),
            Locations=("Location_ID", "count")
        ).reset_index()
        
        fig_reg_sales = px.bar(
            reg_stats, 
            x="Region", 
            y="Sales", 
            text_auto=".2s",
            labels={"Sales": "Sales Volume ($)"},
            color="Region",
            color_discrete_sequence=px.colors.qualitative.Dark24
        )
        fig_reg_sales.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
            height=350,
            margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(fig_reg_sales, use_container_width=True)

    with col_chart2:
        st.markdown('<div class="section-title">Competitor vs Company Store Presence</div>', unsafe_allow_html=True)
        store_presence_dist = df_analyzed["Store_Presence"].value_counts().reset_index()
        store_presence_dist.columns = ["Status", "Count"]
        
        fig_pie = px.pie(
            store_presence_dist, 
            names="Status", 
            values="Count",
            color="Status",
            color_discrete_map={
                "Existing Store": "#2563eb",
                "Competitor Store": "#ef4444",
                "No Store": "#e2e8f0"
            },
            hole=0.4
        )
        fig_pie.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=10, r=10, t=10, b=10),
            height=350
        )
        st.plotly_chart(fig_pie, use_container_width=True)
        
    # Visualizations Row 2
    st.markdown('<div class="section-title">Sales Volume vs. Customer Count Density</div>', unsafe_allow_html=True)
    fig_scatter = px.scatter(
        df_analyzed, 
        x="Customer_Count", 
        y="Sales_Volume", 
        color="Store_Presence",
        hover_data=["Location_ID", "City", "Region"],
        size="Sales_Volume",
        labels={"Customer_Count": "Customer Count Density", "Sales_Volume": "Sales Volume ($)"},
        color_discrete_map={
            "Existing Store": "#2563eb",
            "Competitor Store": "#ef4444",
            "No Store": "#fbbf24"
        }
    )
    fig_scatter.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=400,
        margin=dict(l=10, r=10, t=10, b=10)
    )
    fig_scatter.update_xaxes(showgrid=True, gridcolor='#e2e8f0')
    fig_scatter.update_yaxes(showgrid=True, gridcolor='#e2e8f0')
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Statistical Table Summary
    st.markdown('<div class="section-title">Regional Statistical Summary Metrics</div>', unsafe_allow_html=True)
    
    reg_summary_table = df_analyzed.groupby(["Region", "City"]).agg(
        Total_Sales=("Sales_Volume", "sum"),
        Avg_Sales_Per_Loc=("Sales_Volume", "mean"),
        Total_Customers=("Customer_Count", "sum"),
        Store_Count=("Location_ID", "count")
    ).reset_index()
    
    reg_summary_table["Total_Sales"] = reg_summary_table["Total_Sales"].map("${:,.2f}".format)
    reg_summary_table["Avg_Sales_Per_Loc"] = reg_summary_table["Avg_Sales_Per_Loc"].map("${:,.2f}".format)
    reg_summary_table["Total_Customers"] = reg_summary_table["Total_Customers"].map("{:,}".format)
    
    st.dataframe(reg_summary_table, use_container_width=True, hide_index=True)


# ==================== TAB 2: GEOSPATIAL INTELLIGENCE MAP ====================
with tab_map:
    st.markdown('<div class="section-title">Interactive GIS Expansion Planner</div>', unsafe_allow_html=True)
    
    col_map_desc, col_map_legend = st.columns([3, 1])
    with col_map_desc:
        st.write(
            "This map features multiple layers. Toggle between existing network pins, competitor pins, candidate sites, "
            "and a high-resolution heatmap showing customer density gradients. "
            "Click on any marker to inspect local store metrics and candidate Opportunity Scores."
        )
    with col_map_legend:
        st.markdown("""
        <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 8px; font-size: 0.85rem;">
            <strong>Legend:</strong><br>
            🔵 Blue Pin = Existing Store<br>
            🔴 Red Pin = Competitor Store<br>
            🟢 Green Pin = Recommended Site (Top 5)<br>
            🟡 Yellow Circle = Other Potential Candidates
        </div>
        """, unsafe_allow_html=True)

    # Compute center coordinates
    center_lat = float(df_analyzed["Latitude"].mean())
    center_lon = float(df_analyzed["Longitude"].mean())
    
    # Initialize Folium Map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=5, control_scale=True)
    
    # Add Heatmap Layer representing customer density
    heat_data = [[row["Latitude"], row["Longitude"], row["Customer_Count"]] for _, row in df_analyzed.iterrows()]
    heatmap_layer = HeatMap(heat_data, name="Customer Density Heatmap", min_opacity=0.3, max_zoom=18, radius=25, blur=15)
    heatmap_layer.add_to(m)
    
    # Group marker layers
    existing_group = folium.FeatureGroup(name="Our Stores (Blue)")
    competitor_group = folium.FeatureGroup(name="Competitor Stores (Red)")
    candidates_group = folium.FeatureGroup(name="Top Opportunity Sites (Green)")
    other_candidates_group = folium.FeatureGroup(name="Other Potential Sites (Yellow)")
    
    # Existing company stores (Blue)
    for _, row in df_analyzed[df_analyzed["Store_Presence"] == "Existing Store"].iterrows():
        popup_html = f"""
        <div style="font-family: 'Outfit', sans-serif; width: 220px;">
            <h4 style="margin: 0 0 5px 0; color: #1e3a8a;">Our Store: {row['Location_ID']}</h4>
            <b>City:</b> {row['City']}<br>
            <b>Sales:</b> ${row['Sales_Volume']:,.2f}<br>
            <b>Customers:</b> {row['Customer_Count']:,}
        </div>
        """
        folium.Marker(
            location=[row["Latitude"], row["Longitude"]],
            icon=folium.Icon(color="blue", icon="shopping-cart", prefix="fa"),
            popup=folium.Popup(popup_html, max_width=250)
        ).add_to(existing_group)
        
    # Competitor stores (Red)
    for _, row in df_analyzed[df_analyzed["Store_Presence"] == "Competitor Store"].iterrows():
        popup_html = f"""
        <div style="font-family: 'Outfit', sans-serif; width: 220px;">
            <h4 style="margin: 0 0 5px 0; color: #991b1b;">Competitor Store</h4>
            <b>City:</b> {row['City']}<br>
            <b>Est. Sales:</b> ${row['Sales_Volume']:,.2f}<br>
            <b>Est. Customers:</b> {row['Customer_Count']:,}
        </div>
        """
        folium.Marker(
            location=[row["Latitude"], row["Longitude"]],
            icon=folium.Icon(color="red", icon="ban", prefix="fa"),
            popup=folium.Popup(popup_html, max_width=250)
        ).add_to(competitor_group)
        
    # Recommended Expansion Sites (Green)
    top_ids = top_expansion_sites["Location_ID"].values
    for _, row in top_expansion_sites.iterrows():
        popup_html = f"""
        <div style="font-family: 'Outfit', sans-serif; width: 260px;">
            <h4 style="margin: 0 0 5px 0; color: #065f46; border-bottom: 1px solid #e2e8f0; padding-bottom: 3px;">🌟 Recommended Expansion Site</h4>
            <b>Location ID:</b> {row['Location_ID']}<br>
            <b>City:</b> {row['City']} ({row['Region']} Region)<br>
            <b>Sales Potential:</b> ${row['Sales_Volume']:,.2f}<br>
            <b>Customer Density:</b> {row['Customer_Count']:,}<br>
            <b>Local Competitors ({expansion_radius}km):</b> {int(row['Local_Competitor_Stores'])}<br>
            <div style="background-color: #dcfce7; padding: 5px; border-radius: 4px; margin-top: 5px; font-weight: bold; color: #15803d; text-align: center;">
                Opportunity Score: {row['Opportunity_Score']:.2f}
            </div>
        </div>
        """
        folium.Marker(
            location=[row["Latitude"], row["Longitude"]],
            icon=folium.Icon(color="green", icon="star", prefix="fa"),
            popup=folium.Popup(popup_html, max_width=280)
        ).add_to(candidates_group)
        
    # Other candidate locations (Yellow circles)
    other_cands = df_analyzed[(df_analyzed["Is_Candidate"] == True) & (~df_analyzed["Location_ID"].isin(top_ids))]
    for _, row in other_cands.iterrows():
        popup_html = f"""
        <div style="font-family: 'Outfit', sans-serif; width: 240px;">
            <h4 style="margin: 0 0 5px 0; color: #b45309;">Potential Site</h4>
            <b>Location ID:</b> {row['Location_ID']}<br>
            <b>City:</b> {row['City']}<br>
            <b>Sales Potential:</b> ${row['Sales_Volume']:,.2f}<br>
            <b>Customers:</b> {row['Customer_Count']:,}<br>
            <b>Opportunity Score:</b> {row['Opportunity_Score']:.2f}
        </div>
        """
        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=8,
            color="#d97706",
            fill=True,
            fill_color="#f59e0b",
            fill_opacity=0.7,
            popup=folium.Popup(popup_html, max_width=250)
        ).add_to(other_candidates_group)
        
    # Add groups to map
    existing_group.add_to(m)
    competitor_group.add_to(m)
    candidates_group.add_to(m)
    other_candidates_group.add_to(m)
    
    # Layer control
    folium.LayerControl().add_to(m)
    
    # Display the map inside Streamlit
    st_folium(m, width="100%", height=550, returned_objects=[])
    
    # Display table of Top 5 Recommended Sites
    st.markdown('<div class="section-title">Top 5 Recommended Expansion Candidates (Detailed Matrix)</div>', unsafe_allow_html=True)
    top_matrix = top_expansion_sites[[
        "Location_ID", "City", "Region", "Latitude", "Longitude", "Sales_Volume", "Customer_Count", "Local_Competitor_Stores", "Opportunity_Score"
    ]].copy()
    top_matrix.rename(columns={
        "Location_ID": "Location ID",
        "Sales_Volume": "Est. Sales Potential ($)",
        "Customer_Count": "Est. Customer Density",
        "Local_Competitor_Stores": "Nearby Competitors",
        "Opportunity_Score": "Opportunity Score"
    }, inplace=True)
    
    st.dataframe(
        top_matrix.style.format({
            "Est. Sales Potential ($)": "${:,.2f}",
            "Est. Customer Density": "{:,}",
            "Nearby Competitors": "{:.0f}",
            "Opportunity Score": "{:.2f}"
        }), 
        use_container_width=True, 
        hide_index=True
    )


# ==================== TAB 3: CUSTOMER HOTSPOT CLUSTERS ====================
with tab_clusters:
    st.markdown('<div class="section-title">Customer Density Hotspots (Clustering Analytics)</div>', unsafe_allow_html=True)
    st.write(
        f"This section displays customer hotspots identified via machine learning clustering using **{cluster_algo.split('(')[0]}**. "
        "Clustering groupings identify geographic regions with high concentrations of customer activity and sales, helping define regional marketing territories."
    )
    
    # Generate Plotly Mapbox scatter plot of clusters
    # Use OpenStreetMap styled Mapbox plot (free, no token required)
    fig_cluster_map = px.scatter_mapbox(
        df_analyzed, 
        lat="Latitude", 
        lon="Longitude", 
        color=df_analyzed["Cluster_ID"].astype(str),
        size="Customer_Count",
        hover_data=["Location_ID", "City", "Region", "Store_Presence", "Sales_Volume"],
        labels={"color": "Cluster Group"},
        zoom=3.8,
        color_discrete_sequence=px.colors.qualitative.Alphabet
    )
    fig_cluster_map.update_layout(
        mapbox_style="open-street-map",
        margin=dict(l=0, r=0, t=10, b=0),
        height=500,
        paper_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig_cluster_map, use_container_width=True)
    
    # Cluster Metrics Table
    st.markdown('<div class="section-title">Cluster Summary Profiles</div>', unsafe_allow_html=True)
    
    cluster_profile = df_analyzed.groupby("Cluster_ID").agg(
        Point_Count=("Location_ID", "count"),
        Total_Sales=("Sales_Volume", "sum"),
        Avg_Sales=("Sales_Volume", "mean"),
        Total_Customers=("Customer_Count", "sum"),
        Avg_Lat=("Latitude", "mean"),
        Avg_Lon=("Longitude", "mean"),
        Existing_Stores_Count=("Store_Presence", lambda x: np.sum(x == "Existing Store")),
        Competitor_Stores_Count=("Store_Presence", lambda x: np.sum(x == "Competitor Store"))
    ).reset_index()
    
    # Clean up formatting
    cluster_profile.rename(columns={"Cluster_ID": "Cluster ID", "Point_Count": "Market Points"}, inplace=True)
    cluster_profile["Total_Sales"] = cluster_profile["Total_Sales"].map("${:,.2f}".format)
    cluster_profile["Avg_Sales"] = cluster_profile["Avg_Sales"].map("${:,.2f}".format)
    cluster_profile["Total_Customers"] = cluster_profile["Total_Customers"].map("{:,}".format)
    cluster_profile["Avg_Lat"] = cluster_profile["Avg_Lat"].round(4)
    cluster_profile["Avg_Lon"] = cluster_profile["Avg_Lon"].round(4)
    
    st.dataframe(cluster_profile, use_container_width=True, hide_index=True)


# ==================== TAB 4: BUSINESS EXPANSION REPORT ====================
with tab_report:
    st.markdown('<div class="section-title">Automated Market Intelligence & Site Selection Report</div>', unsafe_allow_html=True)
    
    # Instantiate Report Generator
    rg = ReportGenerator(processor, analyzer)
    markdown_report = rg.generate_report_content(radius_km=expansion_radius)
    
    # Download Buttons Row
    col_download_md, col_download_html, _ = st.columns([1.2, 1.2, 4])
    
    with col_download_md:
        st.download_button(
            label="📥 Download Markdown Report",
            data=markdown_report,
            file_name=f"market_expansion_report_{expansion_radius}km.md",
            mime="text/markdown"
        )
        
    with col_download_html:
        html_report = rg.generate_html_report(markdown_report)
        st.download_button(
            label="📥 Download HTML Report",
            data=html_report,
            file_name=f"market_expansion_report_{expansion_radius}km.html",
            mime="text/html"
        )
        
    st.markdown("---")
    
    # Display the report styled beautifully
    st.markdown(markdown_report)
