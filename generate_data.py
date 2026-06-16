import os
import pandas as pd
import numpy as np

def generate_geospatial_data(output_path="data/geospatial_sales_data.csv", num_points=400, seed=42):
    np.random.seed(seed)
    
    # Define cities and their core coordinates
    city_cores = {
        "East": [
            {"city": "New York", "lat": 40.7128, "lon": -74.0060, "weight": 0.35},
            {"city": "Boston", "lat": 42.3601, "lon": -71.0589, "weight": 0.15},
            {"city": "Philadelphia", "lat": 39.9526, "lon": -75.1652, "weight": 0.15},
            {"city": "Washington DC", "lat": 38.9072, "lon": -77.0369, "weight": 0.15},
            {"city": "Miami", "lat": 25.7617, "lon": -80.1918, "weight": 0.20} # grouped south-east into east/south
        ],
        "West": [
            {"city": "Los Angeles", "lat": 34.0522, "lon": -118.2437, "weight": 0.40},
            {"city": "San Francisco", "lat": 37.7749, "lon": -122.4194, "weight": 0.30},
            {"city": "Seattle", "lat": 47.6062, "lon": -122.3321, "weight": 0.15},
            {"city": "Denver", "lat": 39.7392, "lon": -104.9903, "weight": 0.15}
        ],
        "Midwest": [
            {"city": "Chicago", "lat": 41.8781, "lon": -87.6298, "weight": 0.50},
            {"city": "Detroit", "lat": 42.3314, "lon": -83.0458, "weight": 0.20},
            {"city": "Minneapolis", "lat": 44.9778, "lon": -93.2650, "weight": 0.15},
            {"city": "St. Louis", "lat": 38.6270, "lon": -90.1994, "weight": 0.15}
        ],
        "South": [
            {"city": "Houston", "lat": 29.7604, "lon": -95.3698, "weight": 0.35},
            {"city": "Atlanta", "lat": 33.7490, "lon": -84.3880, "weight": 0.25},
            {"city": "Dallas", "lat": 32.7767, "lon": -96.7970, "weight": 0.25},
            {"city": "Nashville", "lat": 36.1627, "lon": -86.7816, "weight": 0.15}
        ]
    }
    
    regions = list(city_cores.keys())
    data = []
    
    for i in range(num_points):
        # Choose a region
        region = np.random.choice(regions, p=[0.3, 0.25, 0.22, 0.23])
        cities = city_cores[region]
        
        # Choose a city based on weight
        city_weights = [c["weight"] for c in cities]
        city_info = np.random.choice(cities, p=city_weights)
        city_name = city_info["city"]
        
        # Generate coordinates with small spread around city center (suburbs/neighborhoods)
        lat_spread = 0.08 + np.random.exponential(0.05)
        lon_spread = 0.08 + np.random.exponential(0.05)
        lat = city_info["lat"] + np.random.normal(0, lat_spread)
        lon = city_info["lon"] + np.random.normal(0, lon_spread)
        
        # We will determine store presence status
        # 15% existing stores, 30% competitor stores, 55% no store (potential customer hotspots)
        store_presence = np.random.choice(
            ["Existing Store", "Competitor Store", "No Store"], 
            p=[0.18, 0.32, 0.50]
        )
        
        # Generate sales volume and customer count
        # In a real business, sales correlate with customer count. Let's model that.
        # Let's also create some explicit untapped markets: zones with high density and high sales potential but "No Store" store presence.
        is_untapped_hotspot = (np.random.rand() < 0.15) and (store_presence == "No Store")
        
        if is_untapped_hotspot:
            # High sales, high customers, no presence
            customer_count = int(np.random.normal(8000, 2000))
            sales_volume = customer_count * np.random.uniform(90, 140)
        else:
            # Regular distributions
            if store_presence == "Existing Store":
                customer_count = int(np.random.normal(4500, 1500))
                sales_volume = customer_count * np.random.uniform(70, 110)
            elif store_presence == "Competitor Store":
                customer_count = int(np.random.normal(5000, 1800))
                sales_volume = customer_count * np.random.uniform(75, 115)
            else:
                # Regular areas with no presence (low to mid density)
                customer_count = int(np.random.normal(2500, 1000))
                sales_volume = customer_count * np.random.uniform(60, 95)
                
        # Ensure non-negative and reasonable values
        customer_count = max(50, customer_count)
        sales_volume = max(5000.0, round(sales_volume, 2))
        
        data.append({
            "Location_ID": f"LOC_{i+1:04d}",
            "Region": region,
            "City": city_name,
            "Latitude": round(lat, 5),
            "Longitude": round(lon, 5),
            "Sales_Volume": sales_volume,
            "Customer_Count": customer_count,
            "Store_Presence": store_presence
        })
        
    df = pd.DataFrame(data)
    
    # Introduce a few missing or malformed values for data cleaning illustration (5% of data)
    for index in df.sample(frac=0.03, random_state=101).index:
        col = np.random.choice(["Sales_Volume", "Customer_Count", "Latitude", "Longitude"])
        if col in ["Sales_Volume", "Customer_Count"]:
            df.at[index, col] = np.nan
        else:
            # Malformed coordinates or coordinates set to out of bounds
            df.at[index, col] = 999.0 if col == "Latitude" else np.nan
            
    # Ensure data directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created with {num_points} records at: {output_path}")
    print(df["Store_Presence"].value_counts())
    
if __name__ == "__main__":
    generate_geospatial_data()
