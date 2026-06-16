import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculates the great-circle distance between two points on the Earth's surface
    using the Haversine formula. Coordinates are in degrees.
    Returns distance in kilometers.
    """
    # Convert degrees to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    # Differences
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    # Haversine formula
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    c = 2.0 * np.arcsin(np.sqrt(a))
    km = 6371.0088 * c
    return km

class GeospatialAnalyzer:
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        
    def perform_kmeans_clustering(self, n_clusters: int = 5) -> pd.DataFrame:
        """
        Performs K-Means clustering on the coordinates to group locations.
        Adds a 'Cluster_ID' column to the DataFrame.
        """
        logging.info(f"Performing K-Means clustering with k={n_clusters}")
        coords = self.data[["Latitude", "Longitude"]].values
        
        # Standardize features for K-Means
        scaler = StandardScaler()
        coords_scaled = scaler.fit_transform(coords)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.data["Cluster_ID"] = kmeans.fit_predict(coords_scaled)
        
        # Calculate cluster centroids (in original coordinate space)
        centroids = self.data.groupby("Cluster_ID")[["Latitude", "Longitude"]].mean()
        logging.info(f"K-Means completed. Cluster centers:\n{centroids}")
        return self.data

    def perform_dbscan_clustering(self, eps_km: float = 20.0, min_samples: int = 5) -> pd.DataFrame:
        """
        Performs DBSCAN clustering on the coordinates using Haversine distance.
        eps_km is the maximum distance between two samples in kilometers.
        Adds a 'Cluster_ID' column to the DataFrame. Noise points are marked as -1.
        """
        logging.info(f"Performing DBSCAN clustering with eps={eps_km} km, min_samples={min_samples}")
        coords = self.data[["Latitude", "Longitude"]].values
        coords_rad = np.radians(coords)
        
        # Earth's radius in kilometers
        EARTH_RADIUS = 6371.0088
        eps_rad = eps_km / EARTH_RADIUS
        
        dbscan = DBSCAN(eps=eps_rad, min_samples=min_samples, metric="haversine")
        self.data["Cluster_ID"] = dbscan.fit_predict(coords_rad)
        
        noise_count = (self.data["Cluster_ID"] == -1).sum()
        num_clusters = len(self.data["Cluster_ID"].unique()) - (1 if -1 in self.data["Cluster_ID"].values else 0)
        logging.info(f"DBSCAN completed. Found {num_clusters} clusters, {noise_count} noise points.")
        return self.data

    def detect_expansion_opportunities(self, radius_km: float = 25.0) -> pd.DataFrame:
        """
        Detects untapped market opportunities based on demand-supply gaps.
        For locations with NO store presence (Store_Presence == 'None'), we calculate:
        - Density of existing branches we have nearby (within radius_km).
        - Density of competitor branches nearby.
        - An Opportunity Score = (Sales_Volume * Customer_Count) / (1 + existing_stores + 0.5 * competitor_stores).
        
        Adds local store count columns and 'Opportunity_Score' to the DataFrame.
        """
        logging.info(f"Detecting expansion opportunities within {radius_km} km radius")
        
        df = self.data.copy()
        
        # Separate stores
        existing = df[df["Store_Presence"] == "Existing Store"]
        competitor = df[df["Store_Presence"] == "Competitor Store"]
        
        local_existing_counts = []
        local_competitor_counts = []
        
        # For each point in the dataset, calculate nearby stores
        for index, row in df.iterrows():
            lat = row["Latitude"]
            lon = row["Longitude"]
            
            # Count existing stores within radius_km
            if not existing.empty:
                dist_existing = haversine_distance(lat, lon, existing["Latitude"].values, existing["Longitude"].values)
                count_existing = np.sum(dist_existing <= radius_km)
            else:
                count_existing = 0
                
            # Count competitor stores within radius_km
            if not competitor.empty:
                dist_competitor = haversine_distance(lat, lon, competitor["Latitude"].values, competitor["Longitude"].values)
                count_competitor = np.sum(dist_competitor <= radius_km)
            else:
                count_competitor = 0
                
            local_existing_counts.append(count_existing)
            local_competitor_counts.append(count_competitor)
            
        df["Local_Existing_Stores"] = local_existing_counts
        df["Local_Competitor_Stores"] = local_competitor_counts
        
        # Calculate Opportunity Score
        # Opportunity Score is only meaningful for 'None' store presence areas (untapped demand)
        # We will calculate for all, but filter/rank primarily on 'None' presence.
        # Scale the sales and customer counts to avoid astronomical numbers
        sales_scaled = df["Sales_Volume"] / 1000.0  # sales in thousands
        cust_scaled = df["Customer_Count"] / 100.0    # customers in hundreds
        
        # Base demand index
        demand_index = sales_scaled * cust_scaled
        
        # Supply presence penalty: existing store count has a higher penalty (e.g. self-cannibalization)
        # Competitor has a moderate penalty
        supply_penalty = 1.0 + (df["Local_Existing_Stores"] * 2.0) + (df["Local_Competitor_Stores"] * 0.8)
        
        df["Opportunity_Score"] = demand_index / supply_penalty
        
        # For existing/competitor stores, let's set Opportunity_Score to 0 or keeping it but identifying only 'No Store' as candidates
        # Let's keep it but make a flag 'Is_Candidate' if it has no store presence
        df["Is_Candidate"] = df["Store_Presence"] == "No Store"
        
        # Let's round scores for clean UI display
        df["Opportunity_Score"] = df["Opportunity_Score"].round(2)
        
        # Sort candidates by Opportunity Score
        self.data = df
        return self.data
    
    def get_top_expansion_locations(self, top_n: int = 5) -> pd.DataFrame:
        """Returns the top N candidate locations for expansion."""
        if "Opportunity_Score" not in self.data.columns:
            self.detect_expansion_opportunities()
            
        candidates = self.data[self.data["Is_Candidate"] == True]
        return candidates.sort_values(by="Opportunity_Score", ascending=False).head(top_n)
