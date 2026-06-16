import pandas as pd
import datetime
import os

class ReportGenerator:
    def __init__(self, data_processor, analyzer):
        self.data_processor = data_processor
        self.analyzer = analyzer

    def generate_report_content(self, radius_km: float = 25.0) -> str:
        """
        Generates the text-based business expansion report in Markdown format.
        """
        # Run summaries and analysis
        summaries = self.data_processor.get_statistical_summaries()
        
        # Ensure opportunity detection is run
        if "Opportunity_Score" not in self.analyzer.data.columns:
            self.analyzer.detect_expansion_opportunities(radius_km=radius_km)
            
        top_candidates = self.analyzer.get_top_expansion_locations(top_n=5)
        
        # Calculate regional counts of candidates
        candidates_all = self.analyzer.data[self.analyzer.data["Is_Candidate"] == True]
        reg_candidates = candidates_all.groupby("Region")["Location_ID"].count().to_dict()
        
        # Build Markdown content
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        report = []
        report.append("# Business Expansion & Market Opportunity Intelligence Report")
        report.append(f"**Generated On:** {now}")
        report.append(f"**Analysis Parameters:** Supply-Demand Search Radius = {radius_km} km")
        report.append("\n---")
        
        # 1. Executive Summary
        report.append("\n## 1. Executive Summary")
        report.append(
            f"This geospatial intelligence report analyzes location-based customer demand and competitive retail footprints "
            f"to identify optimal expansion zones for opening new branches. Based on an analysis of {summaries['total_locations']} "
            f"market points, we have identified **{len(candidates_all)}** potential expansion zones currently unserved by our business. "
            f"A supply-demand gap analysis was conducted to prioritize locations with high sales potential and customer density, "
            f"while discounting areas with heavy existing company presence or competitor saturation."
        )
        
        # 2. Key Performance Indicators
        report.append("\n## 2. Key Performance Indicators (KPIs)")
        report.append("| Metric | Value |")
        report.append("| :--- | :--- |")
        report.append(f"| **Total Sales Volume (Existing Network)** | ${summaries['total_sales']:,.2f} |")
        report.append(f"| **Average Sales per Location** | ${summaries['avg_sales']:,.2f} |")
        report.append(f"| **Total Served Customers** | {summaries['total_customers']:,} |")
        report.append(f"| **Average Customers per Location** | {summaries['avg_customers']:,.1f} |")
        report.append(f"| **Potential Expansion Candidates Identified** | {len(candidates_all)} |")
        
        # 3. Top 5 Recommended Expansion Locations
        report.append("\n## 3. Top 5 Recommended Expansion Locations")
        report.append(
            "These locations represent the highest **Opportunity Scores**, calculated based on high local sales demand "
            "and low existing retail saturation."
        )
        
        report.append("\n| Rank | Location ID | City | Region | Lat / Lon | Est. Sales | Est. Customers | Local Competitors | Opportunity Score |")
        report.append("| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |")
        
        for idx, (_, row) in enumerate(top_candidates.iterrows()):
            lat_lon = f"{row['Latitude']:.4f}, {row['Longitude']:.4f}"
            report.append(
                f"| {idx+1} | **{row['Location_ID']}** | {row['City']} | {row['Region']} | {lat_lon} | "
                f"${row['Sales_Volume']:,.2f} | {row['Customer_Count']:,} | "
                f"{int(row['Local_Competitor_Stores'])} | **{row['Opportunity_Score']:.2f}** |"
            )
            
        # 4. Regional Market Opportunity Breakdown
        report.append("\n## 4. Regional Opportunity & Saturation Analysis")
        report.append(
            "Below is a breakdown of our sales performance and identified opportunity points across each region. "
            "A higher concentration of opportunity sites in a region signifies a strong candidate for regional marketing and deployment."
        )
        
        report.append("\n| Region | Active Served Locations | Total Regional Sales | Avg Sales / Location | Opportunity Candidate Sites |")
        report.append("| :--- | :---: | :--- | :--- | :---: |")
        
        for reg in summaries["regional_summary"]:
            r_name = reg["Region"]
            opp_count = reg_candidates.get(r_name, 0)
            report.append(
                f"| **{r_name}** | {reg['Location_Count']} | ${reg['Total_Sales']:,.2f} | "
                f"${reg['Avg_Sales']:,.2f} | **{opp_count}** |"
            )
            
        # 5. Strategic Recommendations
        report.append("\n## 5. Strategic Recommendations")
        
        first_candidate = top_candidates.iloc[0] if len(top_candidates) > 0 else None
        second_candidate = top_candidates.iloc[1] if len(top_candidates) > 1 else None
        
        report.append("Based on the data and geographic distribution, we recommend the following actions:")
        
        if first_candidate is not None:
            report.append(
                f"1. **Primary Expansion Target:** Focus immediate development resources on **{first_candidate['Location_ID']}** "
                f"in **{first_candidate['City']} ({first_candidate['Region']} Region)**. This site exhibits an exceptional "
                f"Opportunity Score of **{first_candidate['Opportunity_Score']}**, driven by an estimated sales potential of "
                f"${first_candidate['Sales_Volume']:,.2f} and {first_candidate['Customer_Count']:,} customers, "
                f"with only {int(first_candidate['Local_Competitor_Stores'])} local competitor stores and zero existing company footprint."
            )
            
        if second_candidate is not None:
            report.append(
                f"2. **Secondary Expansion Target:** Prioritize **{second_candidate['Location_ID']}** "
                f"in **{second_candidate['City']} ({second_candidate['Region']} Region)** as a secondary site. "
                f"With an Opportunity Score of **{second_candidate['Opportunity_Score']}**, it offers a strong secondary hub."
            )
            
        report.append(
            f"3. **Competitor Defensive Play:** Monitor areas with high competitor densities (such as locations with more than 3 competitors nearby). "
            f"In these areas, instead of opening standard large-format branches, consider small-format pickup lockers or digital nodes to capture market share."
        )
        
        report.append(
            f"4. **Regional Strategy:** Leverage the high concentration of opportunity points to optimize regional shipping and distribution "
            f"routes, ensuring that new stores are backed by a robust supply chain network."
        )
        
        return "\n".join(report)

    def generate_html_report(self, markdown_content: str) -> str:
        """
        Converts the markdown report to a formatted, self-contained HTML page
        with premium aesthetics.
        """
        import markdown
        
        try:
            # Try to convert markdown to html using markdown library if available,
            # otherwise do a basic line-by-line formatting.
            html_body = markdown.markdown(markdown_content, extensions=['tables'])
        except Exception:
            # Fallback very basic markdown-to-html converter for tables and lists
            html_body = markdown_content.replace("\n", "<br>")
            
        html_template = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Business Expansion Intelligence Report</title>
    <style>
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            line-height: 1.6;
            color: #333333;
            max-width: 900px;
            margin: 0 auto;
            padding: 40px 20px;
            background-color: #f8fafc;
        }}
        .container {{
            background: #ffffff;
            padding: 40px;
            border-radius: 12px;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06);
        }}
        h1 {{
            color: #0f172a;
            font-size: 2.2rem;
            margin-top: 0;
            border-bottom: 2px solid #e2e8f0;
            padding-bottom: 15px;
        }}
        h2 {{
            color: #1e293b;
            font-size: 1.5rem;
            margin-top: 30px;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 8px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 0.95rem;
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #e2e8f0;
        }}
        th {{
            background-color: #f1f5f9;
            color: #475569;
            font-weight: 600;
        }}
        tr:hover {{
            background-color: #f8fafc;
        }}
        ul, ol {{
            padding-left: 20px;
        }}
        li {{
            margin-bottom: 8px;
        }}
        code {{
            background-color: #f1f5f9;
            padding: 2px 6px;
            border-radius: 4px;
            font-family: monospace;
        }}
        .badge {{
            background-color: #dcfce7;
            color: #15803d;
            padding: 2px 8px;
            border-radius: 12px;
            font-weight: bold;
            font-size: 0.85rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        {html_body}
    </div>
</body>
</html>
"""
        return html_template

    def save_reports(self, base_filename: str = "reports/business_expansion_report", radius_km: float = 25.0):
        """
        Generates and saves the reports in both Markdown and HTML format.
        """
        os.makedirs(os.path.dirname(base_filename), exist_ok=True)
        
        md_content = self.generate_report_content(radius_km=radius_km)
        
        # Save Markdown
        md_path = f"{base_filename}.md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)
            
        # Save HTML
        html_content = self.generate_html_report(md_content)
        html_path = f"{base_filename}.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
            
        print(f"Reports saved successfully:\n- {md_path}\n- {html_path}")
        return md_path, html_path
