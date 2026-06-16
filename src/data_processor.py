import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class DataProcessor:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.raw_data = None
        self.cleaned_data = None
        self.geodf = None
        self.cleaning_report = {}

    def load_data(self) -> pd.DataFrame:
        """Loads dataset from the specified file path."""
        try:
            logging.info(f"Loading data from {self.file_path}")
            self.raw_data = pd.read_csv(self.file_path)
            self.cleaning_report["raw_row_count"] = len(self.raw_data)
            return self.raw_data
        except Exception as e:
            logging.error(f"Error loading data: {e}")
            raise e

    def clean_and_validate(self) -> pd.DataFrame:
        """
        Cleans and validates the dataset:
        1. Validates coordinate ranges (Latitude [-90, 90], Longitude [-180, 180]).
        2. Drops rows with missing or invalid coordinates.
        3. Imputes missing sales volumes and customer counts based on City & Store_Presence median.
        4. Validates data types.
        """
        if self.raw_data is None:
            self.load_data()
            
        df = self.raw_data.copy()
        initial_len = len(df)
        
        # 1. Validate coordinates - drop NaN or out of bound coords
        valid_coords_mask = (
            df["Latitude"].notna() &
            df["Longitude"].notna() &
            (df["Latitude"] >= -90) & (df["Latitude"] <= 90) &
            (df["Longitude"] >= -180) & (df["Longitude"] <= 180)
        )
        
        dropped_coords_count = initial_len - valid_coords_mask.sum()
        df = df[valid_coords_mask].copy()
        self.cleaning_report["dropped_coordinates_count"] = dropped_coords_count
        
        # 2. Convert coordinate types to float
        df["Latitude"] = df["Latitude"].astype(float)
        df["Longitude"] = df["Longitude"].astype(float)
        
        # 3. Handle missing Sales_Volume and Customer_Count (imputation)
        # We group by City and Store_Presence to get the median for imputation
        grouped = df.groupby(["City", "Store_Presence"])
        
        # Impute Sales_Volume
        sales_null_count = df["Sales_Volume"].isna().sum()
        df["Sales_Volume"] = df.groupby(["City", "Store_Presence"])["Sales_Volume"].transform(
            lambda x: x.fillna(x.median() if not x.dropna().empty else df["Sales_Volume"].median())
        )
        # Ensure no residual NaNs (in case group medians were all NaN)
        df["Sales_Volume"] = df["Sales_Volume"].fillna(df["Sales_Volume"].median())
        self.cleaning_report["imputed_sales_count"] = sales_null_count
        
        # Impute Customer_Count
        cust_null_count = df["Customer_Count"].isna().sum()
        df["Customer_Count"] = df.groupby(["City", "Store_Presence"])["Customer_Count"].transform(
            lambda x: x.fillna(x.median() if not x.dropna().empty else df["Customer_Count"].median())
        )
        df["Customer_Count"] = df["Customer_Count"].fillna(df["Customer_Count"].median())
        df["Customer_Count"] = df["Customer_Count"].round().astype(int)
        self.cleaning_report["imputed_customer_count"] = cust_null_count
        
        # 4. Final Type Conversions & Validations
        df["Sales_Volume"] = df["Sales_Volume"].astype(float)
        
        self.cleaned_data = df.reset_index(drop=True)
        self.cleaning_report["cleaned_row_count"] = len(self.cleaned_data)
        
        logging.info(f"Data cleaning complete. Report: {self.cleaning_report}")
        return self.cleaned_data

    def to_geopandas(self) -> gpd.GeoDataFrame:
        """Converts cleaned pandas DataFrame to GeoPandas GeoDataFrame."""
        if self.cleaned_data is None:
            self.clean_and_validate()
            
        logging.info("Converting DataFrame to GeoDataFrame")
        # Create shapely Point geometry
        geometry = [Point(xy) for xy in zip(self.cleaned_data.Longitude, self.cleaned_data.Latitude)]
        self.geodf = gpd.GeoDataFrame(self.cleaned_data, geometry=geometry, crs="EPSG:4326")
        return self.geodf

    def get_statistical_summaries(self) -> dict:
        """Generates statistical summaries for the dashboard and reports."""
        if self.cleaned_data is None:
            self.clean_and_validate()
            
        df = self.cleaned_data
        
        # Regional summaries
        reg_summary = df.groupby("Region").agg(
            Total_Sales=("Sales_Volume", "sum"),
            Avg_Sales=("Sales_Volume", "mean"),
            Total_Customers=("Customer_Count", "sum"),
            Avg_Customers=("Customer_Count", "mean"),
            Location_Count=("Location_ID", "count")
        ).reset_index()
        
        # Store presence summaries
        presence_summary = df.groupby("Store_Presence").agg(
            Total_Sales=("Sales_Volume", "sum"),
            Location_Count=("Location_ID", "count")
        ).reset_index()
        
        # Top performing locations overall (where sales are highest)
        top_locations = df.sort_values(by="Sales_Volume", ascending=False).head(10)[
            ["Location_ID", "Region", "City", "Sales_Volume", "Customer_Count", "Store_Presence"]
        ].to_dict(orient="records")
        
        summaries = {
            "total_sales": float(df["Sales_Volume"].sum()),
            "avg_sales": float(df["Sales_Volume"].mean()),
            "total_customers": int(df["Customer_Count"].sum()),
            "avg_customers": float(df["Customer_Count"].mean()),
            "total_locations": len(df),
            "regional_summary": reg_summary.to_dict(orient="records"),
            "presence_summary": presence_summary.to_dict(orient="records"),
            "top_locations": top_locations
        }
        return summaries
