from flask import Flask, render_template, send_file
import pandas as pd
from datetime import timedelta
import plotly.graph_objs as go
import plotly.express as px
import folium
from io import BytesIO
import base64

app = Flask(__name__)

DATA_PATH = "data/Chennai_Delhi_AQI_for_2020_2025.csv"

# Public Diwali dates used (per year)
DIWALI_DATES = {
    2020: pd.Timestamp("2020-11-14"),
    2021: pd.Timestamp("2021-11-04"),
    2022: pd.Timestamp("2022-10-24"),
    2023: pd.Timestamp("2023-11-12"),
    2024: pd.Timestamp("2024-10-31"),
    2025: pd.Timestamp("2025-10-20")
}

# Baseline (safe) AQI per city
BASELINE = {"Chennai": 50, "Delhi": 100}

def load_and_clean():
    df = pd.read_csv(DATA_PATH)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date', 'AQI', 'City'])
    df['Year'] = df['Date'].dt.year
    # Normalize city names (trim)
    df['City'] = df['City'].str.strip()
    return df

def compute_yearwise_metrics(df):
    records = []
    for city in df['City'].unique():
        city_df = df[df['City'] == city].copy()
        for year, diwali_dt in DIWALI_DATES.items():
            ydf = city_df[city_df['Year'] == year]
            if ydf.empty:
                continue
            # Start of year: earliest date in that year
            start_date = ydf['Date'].min()
            start_aqi = ydf.loc[ydf['Date'] == start_date, 'AQI'].mean()

            # Diwali day: find exact or nearest day in that year
            diwali_vals = ydf[ydf['Date'] == diwali_dt]['AQI']
            if diwali_vals.empty:
                # nearest available
                nearest = ydf.iloc[(ydf['Date'] - diwali_dt).abs().argsort()[:1]]
                diwali_aqi = float(nearest['AQI'].iloc[0])
                diwali_date_used = pd.Timestamp(nearest['Date'].iloc[0])
            else:
                diwali_aqi = float(diwali_vals.iloc[0])
                diwali_date_used = diwali_dt

            pct_change = None
            if start_aqi and start_aqi != 0:
                pct_change = ((diwali_aqi - start_aqi) / start_aqi) * 100

            records.append({
                "City": city,
                "Year": year,
                "Start Date": start_date.date(),
                "Start AQI": round(float(start_aqi), 2),
                "Diwali Date": diwali_date_used.date(),
                "Diwali AQI": round(float(diwali_aqi), 2),
                "% Change": round(pct_change, 2) if pct_change is not None else None,
                "Baseline": BASELINE.get(city, None),
                "Excess above baseline": round(float(diwali_aqi - BASELINE.get(city, 0)), 2)
            })
    return pd.DataFrame(records)

def overall_summary(df_yearwise):
    # compute average start, diwali and avg percent change by city
    if df_yearwise.empty:
        return pd.DataFrame()
    summary = df_yearwise.groupby('City').agg({
        'Start AQI':'mean',
        'Diwali AQI':'mean',
        '% Change':'mean',
        'Excess above baseline':'mean'
    }).reset_index()
    summary = summary.round(2)
    return summary

def make_line_chart(df_yearwise):
    # Line chart: Start vs Diwali AQI by Year & City
    fig = go.Figure()
    cities = df_yearwise['City'].unique()
    for city in cities:
        sub = df_yearwise[df_yearwise['City']==city].sort_values('Year')
        fig.add_trace(go.Bar(x=sub['Year'], y=sub['Diwali AQI'],
                             name=f"{city} - Diwali AQI"))
        fig.add_trace(go.Scatter(x=sub['Year'], y=sub['Start AQI'],
                                 mode='lines+markers', name=f"{city} - Start AQI"))
    fig.update_layout(title="Start AQI vs Diwali AQI by Year",
                      xaxis_title="Year", yaxis_title="AQI",
                      barmode='group', template='plotly_white', height=400)
    return fig.to_html(full_html=False, include_plotlyjs='cdn')

def make_percent_chart(df_yearwise):
    # Bar chart: % Change by Year & City
    fig = px.bar(df_yearwise, x='Year', y='% Change', color='City', barmode='group',
                 title="% Increase (Start → Diwali) by Year")
    fig.update_layout(yaxis_title="% Increase", template='plotly_white', height=300)
    return fig.to_html(full_html=False, include_plotlyjs=False)

def make_baseline_comparison(df_yearwise):
    # scatter: Diwali AQI vs Baseline
    df_yearwise['Baseline'] = df_yearwise['Baseline'].astype(float)
    fig = go.Figure()
    for city in df_yearwise['City'].unique():
        sub = df_yearwise[df_yearwise['City']==city]
        fig.add_trace(go.Bar(x=sub['Year'], y=sub['Diwali AQI'], name=f"{city} Diwali AQI"))
    # Add baseline as a line per city if baselines differ, show one line per city
    for city in df_yearwise['City'].unique():
        base = BASELINE.get(city, None)
        if base is not None:
            fig.add_trace(go.Scatter(x=sorted(df_yearwise['Year'].unique()), y=[base]*len(sorted(df_yearwise['Year'].unique())),
                                     mode='lines', name=f"{city} Baseline ({base})", line=dict(dash='dash')))
    fig.update_layout(title="Diwali AQI vs Baseline", xaxis_title="Year", yaxis_title="AQI", template='plotly_white', height=350)
    return fig.to_html(full_html=False, include_plotlyjs=False)

def make_map(df_yearwise, selected_year=None):
    # Basic folium map with two city markers (Chennai/Delhi). Use average lat/lon for simplicity.
    # Coordinates (approx):
    coords = {"Chennai": (13.0827, 80.2707), "Delhi": (28.7041, 77.1025)}
    if selected_year:
        sub = df_yearwise[df_yearwise['Year']==selected_year]
    else:
        sub = df_yearwise.groupby('City').mean().reset_index()  # mean across years
    # Create map
    m = folium.Map(location=[20.5937,78.9629], zoom_start=5)  # center India
    for _, row in sub.iterrows():
        city = row['City']
        lat, lon = coords.get(city, (0,0))
        diwali_aqi = row['Diwali AQI']
        popup = folium.Popup(f"{city}<br>Diwali AQI: {diwali_aqi}", parse_html=True)
        color = 'green' if diwali_aqi <= 50 else 'orange' if diwali_aqi <= 100 else 'red' if diwali_aqi <= 200 else 'darkred'
        folium.CircleMarker(location=(lat, lon), radius=12, color=color, fill=True, fill_opacity=0.7, popup=popup).add_to(m)
    # return HTML as iframe string
    return m._repr_html_()

@app.route("/")
def index():
    df = load_and_clean()
    df_yearwise = compute_yearwise_metrics(df)
    overall = overall_summary(df_yearwise)

    # charts and map
    line_chart = make_line_chart(df_yearwise)
    pct_chart = make_percent_chart(df_yearwise)
    baseline_chart = make_baseline_comparison(df_yearwise)
    # map for latest year default (max year present)
    years_available = sorted(df_yearwise['Year'].unique().tolist()) if not df_yearwise.empty else []
    latest_year = max(years_available) if years_available else None
    map_html = make_map(df_yearwise, selected_year=latest_year)

    # Prepare cards: show overall average numbers per city (rounded)
    card_by_city = {}
    for _, row in overall.iterrows():
        city = row['City']
        card_by_city[city] = {
            "avg_start": row['Start AQI'],
            "avg_diwali": row['Diwali AQI'],
            "avg_pct_change": row['% Change'],
            "avg_excess": round(row['Excess above baseline'], 2)
        }

    return render_template("index.html",
                           cards=card_by_city,
                           line_chart=line_chart,
                           pct_chart=pct_chart,
                           baseline_chart=baseline_chart,
                           map_html=map_html,
                           years=years_available,
                           latest_year=latest_year,
                           df_yearwise=df_yearwise.to_dict(orient='records'))

@app.route("/download-report")
def download_report():
    # simple CSV export of computed yearwise metrics
    df = load_and_clean()
    df_yearwise = compute_yearwise_metrics(df)
    buf = BytesIO()
    df_yearwise.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="aqi_yearwise_summary.csv", mimetype="text/csv")

if __name__ == "__main__":
    app.run()
