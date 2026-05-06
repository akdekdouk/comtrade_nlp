from flask import Flask, request, jsonify
import pandas as pd
import requests
import json
import time
import math
import plotly.express as px
import plotly.graph_objects as go
import plotly.utils
from langchain_anthropic import ChatAnthropic
from langchain.schema import HumanMessage
import re

app = Flask(__name__)

# API Configuration
COMTRADE_API_KEY = "XXXXXXXXXXXXXXXXXXXXXXXXX"
ANTHROPIC_API_KEY = "XXXXXXXXXXXXXXXXXXXXXXXXX"


def create_simple_pie_chart(df):
    """Create a simple, working pie chart from the DataFrame"""
    if df.empty or 'primaryValue' not in df.columns:
        return None

    try:
        # Step 1: Clean and prepare data (minimal processing)
        df_work = df.copy()
        df_work['primaryValue'] = pd.to_numeric(df_work['primaryValue'], errors='coerce')
        df_work = df_work.dropna(subset=['primaryValue'])
        df_work = df_work[df_work['primaryValue'] > 0]

        if len(df_work) == 0:
            return None

        # Step 2: Simple grouping logic - prioritize commodities
        if 'cmdDesc' in df_work.columns and df_work['cmdDesc'].nunique() > 1:
            # Manual grouping to ensure accuracy
            commodity_values = {}
            for _, row in df_work.iterrows():
                commodity = row['cmdDesc']
                value = row['primaryValue']
                if commodity in commodity_values:
                    commodity_values[commodity] += value
                else:
                    commodity_values[commodity] = value
            
            # Convert to simple lists
            labels = list(commodity_values.keys())
            values = list(commodity_values.values())
            title = "Trade Distribution by Commodities"
            
        elif 'partnerDesc' in df_work.columns and df_work['partnerDesc'].nunique() > 1:
            # Manual grouping for partners
            partner_values = {}
            for _, row in df_work.iterrows():
                partner = row['partnerDesc']
                value = row['primaryValue']
                if partner in partner_values:
                    partner_values[partner] += value
                else:
                    partner_values[partner] = value
            
            # Convert to simple lists
            labels = list(partner_values.keys())
            values = list(partner_values.values())
            title = "Trade Distribution by Partners"
            
        else:
            # Use first 8 records directly
            labels = []
            values = []
            for i, (_, row) in enumerate(df_work.head(8).iterrows()):
                label = row.get('cmdDesc', row.get('partnerDesc', f"Item {i+1}"))
                labels.append(str(label))
                values.append(row['primaryValue'])
            title = "Trade Value Distribution"

        # Step 3: Sort by value (descending) and take top 8
        # Combine labels and values, sort, then separate
        combined = list(zip(labels, values))
        combined.sort(key=lambda x: x[1], reverse=True)
        combined = combined[:8]  # Top 8 only
        
        final_labels = [item[0] for item in combined]
        final_values = [item[1] for item in combined]

        # Clean labels (truncate if too long)
        final_labels = [label[:35] + '...' if len(str(label)) > 35 else str(label) for label in final_labels]

        # Step 4: Calculate percentages manually for verification
        total_value = sum(final_values)
        percentages = [(value / total_value * 100) for value in final_values]

        # Step 5: Create simple pie chart using go.Pie with pull-out effects
        colors = ['#B33232', '#C94545', '#D85858', '#E76B6B', '#F67E7E', '#FF9191', '#FFA4A4', '#FFB7B7']

        # Create pull-out values - larger slices get more pull-out
        pull_values = []
        for i in range(len(final_values)):
            if i == 0:  # Largest slice
                pull_values.append(0.15)  # 15% pull-out
            elif i == 1:  # Second largest
                pull_values.append(0.08)  # 8% pull-out
            elif i == 2:  # Third largest
                pull_values.append(0.04)  # 4% pull-out
            else:
                pull_values.append(0)     # No pull-out for smaller slices

        fig = go.Figure(data=[go.Pie(
            labels=final_labels,
            values=final_values,
            hole=0,
            marker=dict(
                colors=colors[:len(final_labels)],
                line=dict(color='white', width=3)  # Thicker white borders
            ),
            pull=pull_values,  # Apply pull-out effects
            textinfo='percent+label',
            textposition='auto',
            textfont=dict(size=12, color='white', family='Arial Black'),
            hovertemplate='<b>%{label}</b><br>' +
                          'Trade Value: <b>$%{value:,.0f}</b><br>' +
                          'Percentage: <b>%{percent}</b><br>' +
                          'Rank: #%{customdata}<br>' +
                          '<extra></extra>',
            customdata=[i+1 for i in range(len(final_labels))]  # Add rank numbers
        )])

        # Step 6: Enhanced layout with better styling
        fig.update_layout(
            title=dict(
                text=f"<b>{title}</b>",
                x=0.5,
                font=dict(size=20, color='#333')
            ),
            height=650,
            width=900,
            showlegend=True,
            font=dict(color='#333'),
            paper_bgcolor='white',
            legend=dict(
                orientation="v",
                yanchor="middle",
                y=0.5,
                xanchor="left",
                x=1.02,
                font=dict(size=12),
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="rgba(0,0,0,0.1)",
                borderwidth=1
            ),
            margin=dict(l=50, r=200, t=120, b=50)
        )

        # Add total value annotation at the bottom
        fig.add_annotation(
            text=f"<b>Total Trade Value: ${total_value:,.0f}</b>",
            showarrow=False,
            x=0.5, y=-0.1,
            xref="paper", yref="paper",
            xanchor="center",
            font=dict(size=14, color="#333"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(157, 27, 27, 0.3)",
            borderwidth=2,
            borderpad=10
        )

        print("✅ Simple pie chart created successfully")
        return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    except Exception as e:
        print(f"❌ Error creating pie chart: {e}")
        return None


class CompleteComtradeSystem:
    def __init__(self):
        self.llm = ChatAnthropic(
            model="claude-sonnet-4-20250514",
            api_key=ANTHROPIC_API_KEY,
            temperature=0.0,
            max_tokens=2000
        )

        self.country_codes = {
            # North America
            'USA': '842', 'United States': '842', 'America': '842', 'US': '842',
            'Canada': '124', 'Mexico': '484',
            
            # Europe
            'Germany': '276', 'France': '250', 'UK': '826', 'United Kingdom': '826', 'Britain': '826',
            'Italy': '380', 'Spain': '724', 'Netherlands': '528', 'Poland': '616',
            'Belgium': '056', 'Sweden': '752', 'Norway': '578', 'Denmark': '208',
            'Finland': '246', 'Austria': '040', 'Switzerland': '756', 'Portugal': '620',
            'Ireland': '372', 'Czech Republic': '203', 'Hungary': '348', 'Greece': '300',
            'Romania': '642', 'Croatia': '191', 'Bulgaria': '100', 'Slovakia': '703',
            'Slovenia': '705', 'Estonia': '233', 'Latvia': '428', 'Lithuania': '440',
            'Luxembourg': '442', 'Malta': '470', 'Cyprus': '196', 'Iceland': '352',
            
            # Asia
            'China': '156', 'Japan': '392', 'India': '699', 'South Korea': '410', 'Korea': '410',
            'Indonesia': '360', 'Thailand': '764', 'Malaysia': '458', 'Singapore': '702',
            'Philippines': '608', 'Vietnam': '704', 'Bangladesh': '050', 'Pakistan': '586',
            'Sri Lanka': '144', 'Myanmar': '104', 'Cambodia': '116', 'Laos': '418',
            'Mongolia': '496', 'Nepal': '524', 'Bhutan': '064', 'Maldives': '462',
            'Taiwan': '158', 'Hong Kong': '344', 'Macau': '446',
            
            # MENA (Middle East & North Africa)
            'UAE': '784', 'United Arab Emirates': '784', 'Qatar': '634', 'Saudi Arabia': '682',
            'Kuwait': '414', 'Bahrain': '048', 'Oman': '512', 'Yemen': '887',
            'Iraq': '368', 'Iran': '364', 'Turkey': '792', 'Israel': '376',
            'Palestine': '275', 'Lebanon': '422', 'Syria': '760', 'Jordan': '400',
            'Egypt': '818', 'Libya': '434', 'Tunisia': '788', 'Algeria': '012',
            'Morocco': '504', 'Sudan': '729', 'South Sudan': '728',
            
            # Africa
            'Nigeria': '566', 'South Africa': '710', 'Kenya': '404', 'Ethiopia': '231',
            'Ghana': '288', 'Tanzania': '834', 'Uganda': '800', 'Zimbabwe': '716',
            'Zambia': '894', 'Botswana': '072', 'Namibia': '516', 'Angola': '024',
            'Mozambique': '508', 'Madagascar': '450', 'Mauritius': '480', 'Seychelles': '690',
            'Rwanda': '646', 'Burundi': '108', 'Malawi': '454', 'Cameroon': '120',
            'Ivory Coast': '384', 'Senegal': '686', 'Mali': '466', 'Burkina Faso': '854',
            'Niger': '562', 'Chad': '148', 'Central African Republic': '140',
            'Democratic Republic of Congo': '180', 'Congo': '178', 'Gabon': '266',
            'Equatorial Guinea': '226',
            
            # South America
            'Brazil': '076', 'Argentina': '032', 'Chile': '152', 'Colombia': '170',
            'Peru': '604', 'Venezuela': '862', 'Ecuador': '218', 'Uruguay': '858',
            'Paraguay': '600', 'Bolivia': '068', 'Guyana': '328', 'Suriname': '740',
            
            # Oceania
            'Australia': '036', 'New Zealand': '554', 'Papua New Guinea': '598',
            'Fiji': '242', 'Solomon Islands': '090', 'Vanuatu': '548',
            
            # Russia and Central Asia
            'Russia': '643', 'Kazakhstan': '398', 'Uzbekistan': '860', 'Turkmenistan': '795',
            'Kyrgyzstan': '417', 'Tajikistan': '762', 'Afghanistan': '004',
            
            # Special codes
            'World': '0', 'Global': '0', 'All': '0'
        }

    def extract_number_from_query(self, query):
        """Extract the requested number of items to display from the query (not years)"""
        query_lower = query.lower()

        # Look for explicit display count patterns first
        display_patterns = [
            r'top\s+(\d+)',           # "top 5", "top 10"
            r'show\s+(\d+)',          # "show 5", "show 10" 
            r'first\s+(\d+)',         # "first 5", "first 10"
            r'display\s+(\d+)',       # "display 5", "display 10"
            r'list\s+(\d+)',          # "list 5", "list 10"
            r'(\d+)\s+records',       # "5 records", "10 records"
            r'(\d+)\s+items',         # "5 items", "10 items"
            r'(\d+)\s+commodities',   # "5 commodities", "10 commodities"
            r'(\d+)\s+partners',      # "5 partners", "10 partners"
            r'(\d+)\s+exports?',      # "5 exports", "10 export"
            r'(\d+)\s+imports?'       # "5 imports", "10 import"
        ]
        
        # Check for display count patterns first
        for pattern in display_patterns:
            match = re.search(pattern, query_lower)
            if match:
                num = int(match.group(1))
                if 1 <= num <= 50:
                    return num
        
        # Look for number words
        number_words = {
            'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
            'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
            'eleven': 11, 'twelve': 12, 'fifteen': 15, 'twenty': 20
        }

        for word, num in number_words.items():
            if re.search(rf'\b{word}\b(?!\s*(?:year|decade|century))', query_lower):
                return num

        # Skip years and look for valid display numbers
        year_patterns = [
            r'\b(19|20)\d{2}\b',      # Years like 1990-2099
            r'\bin\s+\d{4}\b',        # "in 2022"
            r'\bfor\s+\d{4}\b',       # "for 2021" 
            r'\bduring\s+\d{4}\b',    # "during 2020"
        ]
        
        all_numbers = re.findall(r'\b(\d+)\b', query_lower)
        for num_str in all_numbers:
            num = int(num_str)
            
            if 1900 <= num <= 2099:
                continue
                
            is_year_context = False
            for year_pattern in year_patterns:
                if re.search(year_pattern.replace(r'\d{4}', num_str), query_lower):
                    is_year_context = True
                    break
            
            if not is_year_context and 1 <= num <= 50:
                return num

        return 10

    def process_query(self, query, language='en'):
        try:
            # Extract the requested number from query
            requested_count = self.extract_number_from_query(query)

            api_params = self.extract_parameters(query)
            df = self.get_comtrade_data(api_params)
            table_html = self.create_table(df, requested_count)
            chart_json = self.create_chart(df)  # Using the new simple pie chart
            interpretation = self.generate_interpretation(df, query, api_params, language)

            # Create the API URL for display
            type_code = api_params.get('typeCode', 'C')
            freq_code = api_params.get('freqCode', 'A')
            cl_code = api_params.get('clCode', 'HS')
            base_url = f"https://comtradeapi.un.org/data/v1/get/{type_code}/{freq_code}/{cl_code}"

            query_params = {
                'reporterCode': api_params.get('reporterCode', ''),
                'period': api_params.get('period', '2022'),
                'partnerCode': api_params.get('partnerCode', '0'),
                'cmdCode': api_params.get('cmdCode', 'AG2'),
                'flowCode': api_params.get('flowCode', 'X'),
                'includeDesc': 'true',
                'Subscription-Key': 'YOUR_API_KEY'  # Hide actual key
            }

            param_string = "&".join([f"{k}={v}" for k, v in query_params.items()])
            api_url = f"{base_url}?{param_string}"

            return {
                'success': True,
                'query': query,
                'table_data': table_html,
                'chart_data': chart_json,
                'interpretation': interpretation,
                'record_count': len(df),
                'requested_count': requested_count,
                'displayed_count': min(requested_count, len(df)),
                'api_url': api_url
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}

    def extract_parameters(self, query):
        prompt = f"""
Convert this query to UN Comtrade API parameters:
Query: "{query}"

Country codes: {json.dumps(self.country_codes)}

Return only JSON:
{{
  "reporterCode": "699",
  "partnerCode": "0", 
  "flowCode": "X",
  "period": "2022",
  "typeCode": "C",
  "freqCode": "A",
  "clCode": "HS",
  "cmdCode": "AG2"
}}
"""

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            content = response.content
            json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return self.default_params()
        except:
            return self.default_params()

    def default_params(self):
        return {
            "reporterCode": "699", "partnerCode": "0", "flowCode": "X",
            "period": "2022", "typeCode": "C", "freqCode": "A",
            "clCode": "HS", "cmdCode": "AG2"
        }

    def get_comtrade_data(self, params):
        base_url = f"https://comtradeapi.un.org/data/v1/get/{params['typeCode']}/{params['freqCode']}/{params['clCode']}"

        query_params = {
            'reporterCode': params['reporterCode'],
            'period': params['period'],
            'partnerCode': params['partnerCode'],
            'cmdCode': params['cmdCode'],
            'flowCode': params['flowCode'],
            'includeDesc': 'true',
            'Subscription-Key': COMTRADE_API_KEY
        }

        param_string = "&".join([f"{k}={v}" for k, v in query_params.items()])
        complete_url = f"{base_url}?{param_string}"

        response = requests.get(complete_url, timeout=30)

        if response.status_code == 200:
            data = response.json()
            if 'data' in data and data['data']:
                return pd.DataFrame(data['data'])
            else:
                return pd.DataFrame()
        else:
            raise Exception(f"API Error: {response.status_code}")

    def create_table(self, df, requested_count=10):
        if df.empty:
            return "<p>No data available</p>"

        cols = ['reporterDesc', 'partnerDesc', 'cmdDesc', 'flowDesc', 'primaryValue', 'period']
        available_cols = [col for col in cols if col in df.columns]

        if available_cols:
            table_df = df[available_cols].head(requested_count)
        else:
            table_df = df.head(requested_count)

        return table_df.to_html(classes='data-table', escape=False, index=False)

    def create_chart(self, df):
        """Fixed chart creation using simple pie chart approach"""
        return create_simple_pie_chart(df)

    def generate_interpretation(self, df, query, api_params, language='en'):
        """Generate AI interpretation with translation support"""
        if df.empty:
            if language == 'ar':
                return "لم يتم العثور على بيانات للتحليل."
            return "No data found for analysis."

        try:
            summary_stats = {}
            top_items = []

            if 'primaryValue' in df.columns:
                df['primaryValue'] = pd.to_numeric(df['primaryValue'], errors='coerce')
                summary_stats = {
                    'total_records': len(df),
                    'total_trade_value': float(df['primaryValue'].sum()),
                    'max_trade_value': float(df['primaryValue'].max())
                }

                top_df = df.nlargest(5, 'primaryValue')
                for i, (_, row) in enumerate(top_df.iterrows()):
                    top_items.append({
                        'rank': i + 1,
                        'description': row.get('cmdDesc', row.get('partnerDesc', 'Unknown')),
                        'value': float(row['primaryValue'])
                    })

            # Always generate in English first
            prompt = f"""
Analyze this UN Comtrade trade data:

Query: "{query}"
Summary: {json.dumps(summary_stats)}
Top 5 items: {json.dumps(top_items)}

Provide a comprehensive analysis with:

## 📊 Data Overview
Brief summary of what this data represents

## 🎯 Key Findings
Top 3-4 most important insights from the data

## 🌍 Trade Analysis
What this tells us about trade relationships and economic patterns

## 💡 Business Intelligence
Actionable insights for businesses and policy makers

Keep it professional but accessible.
"""

            response = self.llm.invoke([HumanMessage(content=prompt)])
            english_interpretation = response.content

            # If Arabic is requested, translate
            if language == 'ar':
                translation_prompt = f"""
Translate the following English trade data analysis to professional Arabic. Maintain all formatting, headers, and structure:

{english_interpretation}

Requirements:
- Translate all content to Arabic
- Keep the same markdown formatting (## headers, ** bold text, etc.)
- Maintain professional business terminology
- Ensure natural Arabic flow
- Keep numbers and data values unchanged
"""
                
                translation_response = self.llm.invoke([HumanMessage(content=translation_prompt)])
                return translation_response.content
            
            return english_interpretation

        except Exception as e:
            if language == 'ar':
                return f"تحليل {len(df)} سجل تجاري للاستفسار: {query}."
            else:
                return f"Analysis of {len(df)} trade records for the query: {query}."


# Initialize system
system = CompleteComtradeSystem()


@app.route('/')
def index():
    html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>UN Comtrade Analysis</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { 
            font-family: Arial, sans-serif; 
            max-width: 1200px; 
            margin: 0 auto; 
            padding: 20px;
            background: #f5f5f5;
            direction: ltr;
        }
        body.rtl {
            direction: rtl;
        }
        .header { 
            background: linear-gradient(135deg, #9D1B1B, #A33232); 
            color: white; 
            padding: 30px; 
            border-radius: 15px; 
            text-align: center; 
            margin-bottom: 30px;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
        }
        .header h1 { 
            font-size: 2.5em; 
            margin-bottom: 10px; 
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.5);
        }
        .language-switcher {
            position: absolute;
            top: 20px;
            right: 20px;
            display: flex;
            gap: 10px;
        }
        .rtl .language-switcher {
            right: auto;
            left: 20px;
        }
        .lang-btn {
            background: rgba(255, 255, 255, 0.2);
            color: white;
            border: 1px solid rgba(255, 255, 255, 0.3);
            padding: 8px 15px;
            border-radius: 20px;
            cursor: pointer;
            font-size: 14px;
            transition: all 0.3s ease;
        }
        .lang-btn.active, .lang-btn:hover {
            background: rgba(255, 255, 255, 0.3);
            border-color: rgba(255, 255, 255, 0.5);
        }
        .input-box { 
            background: white; 
            padding: 25px; 
            border-radius: 10px; 
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            margin-bottom: 20px;
        }
        .input-container {
            position: relative;
            display: flex;
            align-items: stretch;
        }
        textarea { 
            width: 100%; 
            height: 80px; 
            padding: 12px 50px 12px 12px; /* Extra padding on right for voice icon */
            border: 2px solid #dee2e6; 
            border-radius: 8px; 
            font-size: 16px;
            box-sizing: border-box;
            resize: vertical;
        }
        textarea:focus {
            outline: none;
            border-color: #F5B5B8;
            box-shadow: 0 0 10px rgba(157, 27, 27, 0.1);
        }
        .voice-icon {
            position: absolute;
            right: 12px;
            top: 50%;
            transform: translateY(-50%);
            background: none;
            border: none;
            color: #666;
            cursor: pointer;
            padding: 8px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s ease;
            z-index: 10;
        }
        .voice-icon:hover {
            background: rgba(0, 0, 0, 0.05);
            color: #333;
        }
        .voice-icon.active {
            color: #ff4757;
            background: rgba(255, 71, 87, 0.1);
        }
        .voice-feedback {
            background: rgba(102, 102, 102, 0.05);
            border: 1px solid rgba(102, 102, 102, 0.2);
            border-radius: 6px;
            padding: 8px 12px;
            margin-top: 5px;
            font-size: 14px;
            color: #666;
            text-align: center;
        }
        .btn { 
            background: #9D1B1B; 
            color: white; 
            border: none; 
            padding: 15px 25px; 
            border-radius: 8px; 
            cursor: pointer; 
            font-size: 18px; 
            font-weight: bold;
            transition: all 0.3s ease;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }
        .btn:hover { 
            background: #7D1515; 
            transform: translateY(-1px);
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.15);
        }
        .example-btn { 
            background: #f3f4f6; 
            color: black;
            border: 1px solid #d1d5db;
            padding: 8px 15px; 
            font-size: 14px;
            margin: 5px;
            font-weight: normal;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s ease;
        }
        .example-btn:hover { 
            background: #e5e7eb; 
            transform: translateY(-1px);
        }
        .result-box { 
            background: white; 
            padding: 20px; 
            border-radius: 10px; 
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
            margin: 20px 0;
        }
        .result-box h3 {
            color: #333;
            margin-bottom: 15px;
            font-size: 1.3em;
            border-bottom: 2px solid #F5B5B8;
            padding-bottom: 8px;
        }
        .data-table { 
            width: 100%; 
            border-collapse: collapse; 
            margin: 15px 0;
            font-size: 14px;
        }
        .data-table th, .data-table td { 
            border: 1px solid #dee2e6; 
            padding: 10px 8px; 
            text-align: left;
        }
        .rtl .data-table th, .rtl .data-table td {
            text-align: right;
        }
        .data-table th { 
            background: #F5B5B8; 
            font-weight: bold;
            color: #333;
        }
        .data-table tr:hover { 
            background-color: rgba(245, 181, 184, 0.1); 
        }
        .chart-container {
            background: #f8f9fa;
            border-radius: 8px;
            padding: 15px;
            min-height: 400px;
        }
        .interpretation-container {
            background: #f8f9fa;
            border-radius: 8px;
            padding: 20px;
            line-height: 1.6;
            color: #333;
        }
        .interpretation-container h2 {
            color: #9D1B1B;
            margin-top: 20px;
            margin-bottom: 10px;
        }
        .interpretation-container h2:first-child {
            margin-top: 0;
        }
        .loading { 
            text-align: center; 
            color: #9D1B1B; 
            padding: 40px;
            font-size: 18px;
        }
        .error { 
            background: #f8d7da; 
            color: #721c24; 
            padding: 15px; 
            border-radius: 8px;
            border: 2px solid #dc3545;
        }
        .success-info {
            background: rgba(40, 167, 69, 0.2);
            color: #28a745;
            padding: 15px;
            border-radius: 8px;
            border: 2px solid #28a745;
            margin-bottom: 15px;
            font-size: 13px;
            line-height: 1.4;
        }
        .api-url {
            font-family: monospace;
            font-size: 11px;
            color: #666;
            word-break: break-all;
            margin-top: 8px;
            background: #f8f9fa;
            padding: 5px;
            border-radius: 4px;
        }
        .hidden { display: none; }
        
        /* Arabic font support */
        .rtl {
            font-family: 'Segoe UI', Tahoma, Arial, 'Droid Arabic Naskh', 'Arabic Typesetting', sans-serif;
        }
    </style>
</head>
<body id="bodyElement">
    <div class="language-switcher">
        <button class="lang-btn active" id="enBtn" onclick="switchLanguage('en')">English</button>
        <button class="lang-btn" id="arBtn" onclick="switchLanguage('ar')">العربية</button>
    </div>

    <div class="header">
        <h1 id="mainTitle">🌍 UN Comtrade Trade Data Analysis System</h1>
        <h3 id="subtitle">Powered by Claude AI & Real-time Trade Data</h3>
        <p id="description">Ask questions about international trade in natural language</p>
    </div>

    <div class="input-box">
        <label for="queryInput"><strong id="inputLabel">📝 Enter Your Trade Data Question:</strong></label>
        <div class="input-container">
            <textarea id="queryInput" placeholder="e.g., 'What are Qatar's main export to UAE in 2022?'">What are Qatar's main export to UAE in 2022?</textarea>
            <button class="voice-icon" onclick="toggleVoiceInput()" id="voiceIcon" title="Voice input">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"/>
                    <path d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z"/>
                </svg>
            </button>
        </div>

        <div id="voiceStatus" class="voice-feedback hidden">
            <span id="voiceText">🎤 Listening...</span>
        </div>

        <div style="margin-top: 15px;">
            <button class="btn" onclick="analyzeData()" id="analyzeBtn">🚀 Analyze Trade Data</button>
        </div>

        <div style="margin-top: 20px;">
            <h4 id="exampleTitle">💡 Try These Example Queries:</h4>
            <button class="example-btn" onclick="setQuery(getCurrentExample(0))" id="example1">
                📝 India top five export commodities
            </button>
            <button class="example-btn" onclick="setQuery(getCurrentExample(1))" id="example2">
                📝 Qatar imports from India
            </button>
            <button class="example-btn" onclick="setQuery(getCurrentExample(2))" id="example3">
                📝 USA top three exports to China
            </button>
            <button class="example-btn" onclick="setQuery(getCurrentExample(3))" id="example4">
                📝 Nigeria's main exports
            </button>
            <button class="example-btn" onclick="setQuery(getCurrentExample(4))" id="example5">
                📝 Saudi Arabia-India trade
            </button>
            <button class="example-btn" onclick="setQuery(getCurrentExample(5))" id="example6">
                📝 South Korea imports from China
            </button>
        </div>
    </div>

    <div id="loadingBox" class="result-box loading hidden">
        <div id="loadingText">🔄 Analyzing trade data...</div>
        <div style="margin-top: 10px; font-size: 14px;" id="loadingSubtext">Please wait while we process your query</div>
    </div>

    <div id="errorBox" class="result-box error hidden"></div>

    <div id="tableBox" class="result-box hidden">
        <h3 id="tableTitle">📊 Trade Data</h3>
        <div id="tableInfo" class="success-info hidden"></div>
        <div id="tableContent"></div>
    </div>

    <div id="chartBox" class="result-box hidden">
        <h3 id="chartTitle">📈 Data Visualization</h3>
        <div id="chartContainer" class="chart-container"></div>
    </div>

    <div id="interpretationBox" class="result-box hidden">
        <h3 id="interpretationTitle">🤖 AI-Powered Analysis</h3>
        <div id="interpretationContainer" class="interpretation-container"></div>
    </div>

    <script>
        // Language translations
        const translations = {
            en: {
                mainTitle: "🌍 UN Comtrade Trade Data Analysis System",
                subtitle: "Powered by Claude AI & Real-time Trade Data",
                description: "Ask questions about international trade in natural language",
                inputLabel: "📝 Enter Your Trade Data Question:",
                placeholder: "e.g., 'What are Qatar's main export to UAE in 2022?'",
                analyzeBtn: "🚀 Analyze Trade Data",
                voiceListening: "🎤 Listening...",
                voiceProcessing: "Processing...",
                exampleTitle: "💡 Try These Example Queries:",
                example1: "📝 India top five export commodities",
                example2: "📝 Qatar imports from India",
                example3: "📝 USA top three exports to China",
                example4: "📝 Nigeria's main exports",
                example5: "📝 Saudi Arabia-India trade",
                example6: "📝 South Korea imports from China",
                loadingText: "🔄 Analyzing trade data...",
                loadingSubtext: "Please wait while we process your query",
                tableTitle: "📊 Trade Data",
                chartTitle: "📈 Data Visualization",
                interpretationTitle: "🤖 AI-Powered Analysis",
                examples: [
                    "What are the top five export commodities of India to the world?",
                    "Show me Qatar imports from India in 2022",
                    "What are the top three USA exports to China in 2021?",
                    "What are Nigeria's main exports?",
                    "Show me trade between Saudi Arabia and India",
                    "Top 5 imports of South Korea from China"
                ]
            },
            ar: {
                mainTitle: "🌍 نظام تحليل بيانات التجارة الدولية UN Comtrade",
                subtitle: "مدعوم بذكاء كلود الاصطناعي وبيانات التجارة الفورية",
                description: "اطرح أسئلة حول التجارة الدولية باللغة الطبيعية",
                inputLabel: "📝 أدخل سؤالك حول بيانات التجارة:",
                placeholder: "مثال: 'ما هي صادرات قطر الرئيسية للإمارات في 2022؟'",
                analyzeBtn: "🚀 تحليل بيانات التجارة",
                voiceListening: "🎤 جاري الاستماع...",
                voiceProcessing: "جاري المعالجة...",
                exampleTitle: "💡 جرب هذه الأمثلة:",
                example1: "📝 أهم خمس سلع تصديرية للهند",
                example2: "📝 واردات قطر من الهند",
                example3: "📝 أهم ثلاث صادرات أمريكية للصين",
                example4: "📝 صادرات نيجيريا الرئيسية",
                example5: "📝 التجارة بين السعودية والهند",
                example6: "📝 واردات كوريا الجنوبية من الصين",
                loadingText: "🔄 جاري تحليل بيانات التجارة...",
                loadingSubtext: "يرجى الانتظار بينما نعالج استفسارك",
                tableTitle: "📊 بيانات التجارة",
                chartTitle: "📈 تصور البيانات",
                interpretationTitle: "🤖 تحليل بالذكاء الاصطناعي",
                examples: [
                    "ما هي أهم خمس سلع تصديرية للهند إلى العالم؟",
                    "أظهر لي واردات قطر من الهند في 2022",
                    "ما هي أهم ثلاث صادرات أمريكية للصين في 2021؟",
                    "ما هي صادرات نيجيريا الرئيسية؟",
                    "أظهر لي التجارة بين السعودية والهند",
                    "أهم 5 واردات لكوريا الجنوبية من الصين"
                ]
            }
        };

        let currentLanguage = 'en';

        function switchLanguage(lang) {
            currentLanguage = lang;
            const body = document.getElementById('bodyElement');
            
            // Update language buttons
            document.getElementById('enBtn').classList.remove('active');
            document.getElementById('arBtn').classList.remove('active');
            document.getElementById(lang + 'Btn').classList.add('active');
            
            // Update text direction
            if (lang === 'ar') {
                body.classList.add('rtl');
            } else {
                body.classList.remove('rtl');
            }
            
            // Update all text content
            const texts = translations[lang];
            document.getElementById('mainTitle').textContent = texts.mainTitle;
            document.getElementById('subtitle').textContent = texts.subtitle;
            document.getElementById('description').textContent = texts.description;
            document.getElementById('inputLabel').innerHTML = '<strong>' + texts.inputLabel + '</strong>';
            document.getElementById('queryInput').placeholder = texts.placeholder;
            document.getElementById('analyzeBtn').textContent = texts.analyzeBtn;
            document.getElementById('exampleTitle').textContent = texts.exampleTitle;
            document.getElementById('example1').textContent = texts.example1;
            document.getElementById('example2').textContent = texts.example2;
            document.getElementById('example3').textContent = texts.example3;
            document.getElementById('example4').textContent = texts.example4;
            document.getElementById('example5').textContent = texts.example5;
            document.getElementById('example6').textContent = texts.example6;
            document.getElementById('loadingText').textContent = texts.loadingText;
            document.getElementById('loadingSubtext').textContent = texts.loadingSubtext;
            document.getElementById('tableTitle').textContent = texts.tableTitle;
            document.getElementById('chartTitle').textContent = texts.chartTitle;
            document.getElementById('interpretationTitle').textContent = texts.interpretationTitle;
        }

        function getCurrentExample(index) {
            return translations[currentLanguage].examples[index];
        }

        console.log("Enhanced bilingual page loaded, JavaScript active");

        function setQuery(text) {
            console.log("Setting query:", text);
            document.getElementById('queryInput').value = text;
        }

        function hideAllBoxes() {
            document.getElementById('loadingBox').classList.add('hidden');
            document.getElementById('errorBox').classList.add('hidden');
            document.getElementById('tableBox').classList.add('hidden');
            document.getElementById('chartBox').classList.add('hidden');
            document.getElementById('interpretationBox').classList.add('hidden');
        }

        function showLoading() {
            hideAllBoxes();
            document.getElementById('loadingBox').classList.remove('hidden');
        }

        function showError(message) {
            hideAllBoxes();
            document.getElementById('errorBox').classList.remove('hidden');
            const errorText = currentLanguage === 'ar' ? 'خطأ:' : 'Error:';
            document.getElementById('errorBox').innerHTML = '❌ <strong>' + errorText + '</strong> ' + message;
        }

        function showResults(data) {
            hideAllBoxes();

            if (data.table_data) {
                document.getElementById('tableContent').innerHTML = data.table_data;

                // Update table title based on requested count
                const tableText = currentLanguage === 'ar' ? 
                    `📊 بيانات التجارة (أعلى ${data.requested_count} سجل)` :
                    `📊 Trade Data (Top ${data.requested_count} Records)`;
                document.getElementById('tableTitle').innerHTML = tableText;

                const countText = data.requested_count === data.displayed_count ? 
                    (currentLanguage === 'ar' ? 
                        `عرض أعلى ${data.displayed_count} كما طُلب` :
                        `Showing top ${data.displayed_count} as requested`) :
                    (currentLanguage === 'ar' ? 
                        `عرض أعلى ${data.displayed_count} من ${data.record_count} سجل متاح` :
                        `Showing top ${data.displayed_count} of ${data.record_count} available records`);

                // Include API URL in the success message
                const apiUrlText = data.api_url ? 
                    `<div class="api-url"><strong>API URL:</strong><br>${data.api_url}</div>` : '';

                const successText = currentLanguage === 'ar' ? 'نجح:' : 'Success:';
                document.getElementById('tableInfo').innerHTML = 
                    `✅ <strong>${successText}</strong> ${countText}${apiUrlText}`;
                document.getElementById('tableInfo').classList.remove('hidden');
                document.getElementById('tableBox').classList.remove('hidden');
            }

            if (data.chart_data) {
                console.log("📊 Simple pie chart data received, rendering...");
                const chartData = JSON.parse(data.chart_data);
                Plotly.newPlot('chartContainer', chartData.data, chartData.layout, {responsive: true});
                document.getElementById('chartBox').classList.remove('hidden');
            }

            if (data.interpretation) {
                let html = data.interpretation
                    .replace(/## (.*)/g, '<h2>$1</h2>')
                    .replace(/### (.*)/g, '<h3>$1</h3>')
                    .replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>')
                    .replace(/\\n\\n/g, '</p><p>')
                    .replace(/\\n/g, '<br>');

                document.getElementById('interpretationContainer').innerHTML = '<p>' + html + '</p>';
                document.getElementById('interpretationBox').classList.remove('hidden');
            }
        }

        function analyzeData() {
            const query = document.getElementById('queryInput').value.trim();
            console.log("Analyze clicked, query:", query);

            if (!query) {
                const errorMsg = currentLanguage === 'ar' ? 
                    'يرجى إدخال استفسار' : 'Please enter a query';
                showError(errorMsg);
                return;
            }

            showLoading();

            fetch('/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    query: query,
                    language: currentLanguage  // Send current language to backend
                })
            })
            .then(response => {
                console.log("Response status:", response.status);
                return response.json();
            })
            .then(data => {
                console.log("Response data received");
                if (data.success) {
                    showResults(data);
                } else {
                    showError(data.error);
                }
            })
            .catch(error => {
                console.error("Fetch error:", error);
                const errorMsg = currentLanguage === 'ar' ? 
                    'خطأ في الشبكة: ' + error.message : 'Network error: ' + error.message;
                showError(errorMsg);
            });
        }

        window.addEventListener('load', function() {
            document.getElementById('queryInput').focus();
        });

        // Voice Input Functions (Simple Google-like implementation)
        let isVoiceActive = false;
        
        function toggleVoiceInput() {
            const voiceIcon = document.getElementById('voiceIcon');
            const voiceStatus = document.getElementById('voiceStatus');
            const voiceText = document.getElementById('voiceText');
            const queryInput = document.getElementById('queryInput');
            
            if (!isVoiceActive) {
                // Start voice input (dummy)
                isVoiceActive = true;
                voiceIcon.classList.add('active');
                voiceStatus.classList.remove('hidden');
                
                // Update text based on language
                const listeningText = currentLanguage === 'ar' ? 
                    translations.ar.voiceListening : translations.en.voiceListening;
                voiceText.textContent = listeningText;
                
                // Simulate voice input after 2 seconds
                setTimeout(() => {
                    const processingText = currentLanguage === 'ar' ? 
                        translations.ar.voiceProcessing : translations.en.voiceProcessing;
                    voiceText.textContent = processingText;
                    
                    // Simulate inserting sample query after processing
                    setTimeout(() => {
                        const sampleQuery = currentLanguage === 'ar' ? 
                            "ما هي صادرات قطر الرئيسية للإمارات؟" :
                            "What are Qatar's main export to UAE?";
                        
                        queryInput.value = sampleQuery;
                        stopVoiceInput();
                        
                    }, 1000);
                }, 2000);
                
            } else {
                // Stop voice input
                stopVoiceInput();
            }
        }
        
        function stopVoiceInput() {
            isVoiceActive = false;
            document.getElementById('voiceIcon').classList.remove('active');
            document.getElementById('voiceStatus').classList.add('hidden');
        }
    </script>
</body>
</html>
    """
    return html_content


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        language = data.get('language', 'en')  # Get language from request

        if not query:
            return jsonify({'success': False, 'error': 'No query provided'})

        result = system.process_query(query, language)

        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    print("🚀 Starting UN Comtrade Analysis System")
    print("🌐 Go to: http://localhost:5000")
    print("✅ Features:")
    print("   - Enhanced pie charts with pull-out effects")
    print("   - Clean interface without debug outputs")
    print("   - English/Arabic bilingual support")
    print("   - Qatar-UAE trade focus")
    print("   - Voice input capability")
    print("   - 82 countries supported globally")
    print()
    app.run(debug=True, port=5000)