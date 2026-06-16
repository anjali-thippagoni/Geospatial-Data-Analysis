import unittest
import os
import pandas as pd
import geopandas as gpd
from src.data_processor import DataProcessor
from src.analyzer import GeospatialAnalyzer, haversine_distance
from src.report_generator import ReportGenerator

class TestGeospatialPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_file = "data/geospatial_sales_data.csv"
        # Ensure the synthetic data exists before testing
        if not os.path.exists(cls.data_file):
            from generate_data import generate_geospatial_data
            generate_geospatial_data(cls.data_file, num_points=100)

    def test_haversine_distance(self):
        # Distance between NYC and LA is roughly 3940 km
        dist = haversine_distance(40.7128, -74.0060, 34.0522, -118.2437)
        self.assertAlmostEqual(dist, 3940.0, delta=100.0) # check within 100km

    def test_data_processor_loading_and_cleaning(self):
        processor = DataProcessor(self.data_file)
        raw_df = processor.load_data()
        self.assertIsNotNone(raw_df)
        self.assertTrue(len(raw_df) > 0)
        
        cleaned_df = processor.clean_and_validate()
        self.assertIsNotNone(cleaned_df)
        
        # Verify invalid coordinate values (like 999.0 or NaN) were dropped
        self.assertTrue((cleaned_df["Latitude"] <= 90).all())
        self.assertTrue((cleaned_df["Latitude"] >= -90).all())
        self.assertTrue(cleaned_df["Latitude"].notna().all())
        self.assertTrue(cleaned_df["Longitude"].notna().all())
        
        # Verify missing Sales_Volume and Customer_Count were imputed
        self.assertTrue(cleaned_df["Sales_Volume"].notna().all())
        self.assertTrue(cleaned_df["Customer_Count"].notna().all())
        
        # Verify types
        self.assertTrue(pd.api.types.is_float_dtype(cleaned_df["Sales_Volume"]))
        self.assertTrue(pd.api.types.is_integer_dtype(cleaned_df["Customer_Count"]))

    def test_geopandas_conversion(self):
        processor = DataProcessor(self.data_file)
        geodf = processor.to_geopandas()
        self.assertIsInstance(geodf, gpd.GeoDataFrame)
        self.assertIn("geometry", geodf.columns)
        self.assertEqual(geodf.crs, "EPSG:4326")

    def test_statistical_summaries(self):
        processor = DataProcessor(self.data_file)
        summaries = processor.get_statistical_summaries()
        self.assertIn("total_sales", summaries)
        self.assertIn("regional_summary", summaries)
        self.assertIn("top_locations", summaries)
        self.assertTrue(summaries["total_sales"] > 0)
        self.assertEqual(len(summaries["top_locations"]), 10)

    def test_geospatial_analyzer_clustering(self):
        processor = DataProcessor(self.data_file)
        cleaned_df = processor.clean_and_validate()
        
        analyzer = GeospatialAnalyzer(cleaned_df)
        
        # Test K-Means
        kmeans_df = analyzer.perform_kmeans_clustering(n_clusters=3)
        self.assertIn("Cluster_ID", kmeans_df.columns)
        self.assertEqual(len(kmeans_df["Cluster_ID"].unique()), 3)
        
        # Test DBSCAN
        dbscan_df = analyzer.perform_dbscan_clustering(eps_km=150.0, min_samples=2)
        self.assertIn("Cluster_ID", dbscan_df.columns)

    def test_opportunity_detection_and_reporting(self):
        processor = DataProcessor(self.data_file)
        cleaned_df = processor.clean_and_validate()
        
        analyzer = GeospatialAnalyzer(cleaned_df)
        opportunities_df = analyzer.detect_expansion_opportunities(radius_km=50.0)
        
        self.assertIn("Opportunity_Score", opportunities_df.columns)
        self.assertIn("Local_Existing_Stores", opportunities_df.columns)
        self.assertIn("Local_Competitor_Stores", opportunities_df.columns)
        
        top_n = analyzer.get_top_expansion_locations(top_n=3)
        self.assertEqual(len(top_n), 3)
        # Verify opportunity scores are sorted descending
        self.assertTrue(top_n["Opportunity_Score"].iloc[0] >= top_n["Opportunity_Score"].iloc[1])
        
        # Report generator test
        rg = ReportGenerator(processor, analyzer)
        md_content = rg.generate_report_content(radius_km=50.0)
        self.assertIn("Business Expansion & Market Opportunity Intelligence Report", md_content)
        self.assertIn("Top 5 Recommended Expansion Locations", md_content)
        
        html_content = rg.generate_html_report(md_content)
        self.assertIn("<!DOCTYPE html>", html_content)
        
        # Save test reports
        md_path, html_path = rg.save_reports(base_filename="reports/test_report", radius_km=50.0)
        self.assertTrue(os.path.exists(md_path))
        self.assertTrue(os.path.exists(html_path))
        
        # Clean up test reports
        if os.path.exists(md_path):
            os.remove(md_path)
        if os.path.exists(html_path):
            os.remove(html_path)

if __name__ == "__main__":
    unittest.main()
