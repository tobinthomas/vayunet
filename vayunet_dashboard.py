import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sqlite3
from datetime import datetime, timedelta
import requests
import json
import folium
from streamlit_folium import folium_static

st.set_page_config(
    page_title="VayuNet - Hyperlocal Air Quality Dashboard",
    page_icon="🌬️",
    layout="wide"
)

class VayuNetDashboard:
    def __init__(self, database_path='vayunet_sensors.db'):
        self.database_path = database_path

    def load_sensor_data(self, hours_back=24):
        conn = sqlite3.connect(self.database_path)
        query = '''
            SELECT * FROM sensor_data 
            WHERE timestamp > datetime('now', '-{} hours')
            ORDER BY timestamp DESC
        '''.format(hours_back)

        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

    def load_predictions(self, hours_back=24):
        conn = sqlite3.connect(self.database_path)
        query = '''
            SELECT * FROM predictions 
            WHERE timestamp > datetime('now', '-{} hours')
            ORDER BY timestamp DESC
        '''.format(hours_back)

        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

    def calculate_aqi_category(self, pm25_value):
        if pm25_value <= 30:
            return "Good", "#00FF00"
        elif pm25_value <= 60:
            return "Satisfactory", "#FFFF00"
        elif pm25_value <= 90:
            return "Moderate", "#FFA500"
        elif pm25_value <= 120:
            return "Poor", "#FF0000"
        elif pm25_value <= 250:
            return "Very Poor", "#8B0000"
        else:
            return "Severe", "#800080"

    def create_aqi_heatmap(self, sensor_data):
        # Create Gurugram map
        m = folium.Map(
            location=[28.4595, 77.0266],  # Gurugram center
            zoom_start=12
        )

        # Add sensor points with AQI colors
        for _, row in sensor_data.iterrows():
            if pd.notna(row['latitude']) and pd.notna(row['longitude']):
                pm25 = row['pm25_calibrated'] if pd.notna(row['pm25_calibrated']) else row['pm25_raw']
                category, color = self.calculate_aqi_category(pm25)

                folium.CircleMarker(
                    location=[row['latitude'], row['longitude']],
                    radius=15,
                    popup=f"Sensor: {row['sensor_id']}\nPM2.5: {pm25:.1f} μg/m³\nCategory: {category}",
                    color=color,
                    fill=True,
                    fillOpacity=0.7
                ).add_to(m)

        return m

    def create_time_series_chart(self, sensor_data):
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('PM2.5 Trends', 'PM10 Trends', 'CO2 Levels', 'Temperature & Humidity'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": True}]]
        )

        # Convert timestamp to datetime
        sensor_data['timestamp'] = pd.to_datetime(sensor_data['timestamp'])

        # Group by sensor for plotting
        for sensor_id in sensor_data['sensor_id'].unique():
            sensor_df = sensor_data[sensor_data['sensor_id'] == sensor_id]

            # PM2.5 plot
            fig.add_trace(
                go.Scatter(x=sensor_df['timestamp'], y=sensor_df['pm25_raw'],
                          name=f'{sensor_id} PM2.5', line=dict(width=2)),
                row=1, col=1
            )

            # PM10 plot
            fig.add_trace(
                go.Scatter(x=sensor_df['timestamp'], y=sensor_df['pm10_raw'],
                          name=f'{sensor_id} PM10', line=dict(width=2)),
                row=1, col=2
            )

            # CO2 plot
            fig.add_trace(
                go.Scatter(x=sensor_df['timestamp'], y=sensor_df['co2_raw'],
                          name=f'{sensor_id} CO2', line=dict(width=2)),
                row=2, col=1
            )

            # Temperature plot
            fig.add_trace(
                go.Scatter(x=sensor_df['timestamp'], y=sensor_df['temperature'],
                          name=f'{sensor_id} Temp', line=dict(width=2)),
                row=2, col=2, secondary_y=False
            )

        fig.update_layout(height=800, showlegend=True)
        return fig

    def generate_health_alert(self, current_pm25):
        category, color = self.calculate_aqi_category(current_pm25)

        if current_pm25 <= 30:
            message = "🟢 Air quality is satisfactory. Ideal for outdoor activities."
        elif current_pm25 <= 60:
            message = "🟡 Air quality is acceptable. Sensitive individuals may experience minor issues."
        elif current_pm25 <= 90:
            message = "🟠 Moderate air quality. Sensitive groups should limit outdoor exposure."
        elif current_pm25 <= 120:
            message = "🔴 Poor air quality. Everyone should limit outdoor activities."
        elif current_pm25 <= 250:
            message = "🔴 Very poor air quality. Avoid outdoor activities, especially for sensitive groups."
        else:
            message = "🟣 SEVERE air quality. Emergency conditions - avoid all outdoor activities!"

        return message, category, color

def main():
    st.title("🌬️ VayuNet - Hyperlocal Air Quality Dashboard")
    st.markdown("### Real-time air quality monitoring for Gurugram")

    dashboard = VayuNetDashboard()

    # Sidebar controls
    st.sidebar.header("Dashboard Controls")
    time_range = st.sidebar.selectbox("Time Range", ["1 hour", "6 hours", "24 hours", "7 days"])

    hours_map = {"1 hour": 1, "6 hours": 6, "24 hours": 24, "7 days": 168}
    hours_back = hours_map[time_range]

    # Load data
    sensor_data = dashboard.load_sensor_data(hours_back)

    if sensor_data.empty:
        st.warning("No sensor data available for the selected time range.")
        return

    # Current conditions
    st.header("📊 Current Air Quality Conditions")

    latest_data = sensor_data.iloc[0] if not sensor_data.empty else None

    if latest_data is not None:
        current_pm25 = latest_data['pm25_calibrated'] if pd.notna(latest_data['pm25_calibrated']) else latest_data['pm25_raw']
        alert_message, category, color = dashboard.generate_health_alert(current_pm25)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("PM2.5", f"{current_pm25:.1f} μg/m³", 
                     delta=None, delta_color="off")

        with col2:
            current_pm10 = latest_data['pm10_calibrated'] if pd.notna(latest_data['pm10_calibrated']) else latest_data['pm10_raw']
            st.metric("PM10", f"{current_pm10:.1f} μg/m³")

        with col3:
            st.metric("CO2", f"{latest_data['co2_raw']:.0f} ppm" if pd.notna(latest_data['co2_raw']) else "N/A")

        with col4:
            st.metric("Temperature", f"{latest_data['temperature']:.1f}°C" if pd.notna(latest_data['temperature']) else "N/A")

        # Health alert
        st.info(alert_message)

    # Map visualization
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("🗺️ Hyperlocal AQI Heatmap")

        if not sensor_data.empty:
            aqi_map = dashboard.create_aqi_heatmap(sensor_data)
            folium_static(aqi_map, width=600, height=400)
        else:
            st.warning("No location data available for mapping.")

    with col2:
        st.header("📈 AQI Categories")

        categories = ["Good (0-30)", "Satisfactory (31-60)", "Moderate (61-90)", 
                     "Poor (91-120)", "Very Poor (121-250)", "Severe (251+)"]
        colors = ["#00FF00", "#FFFF00", "#FFA500", "#FF0000", "#8B0000", "#800080"]

        for cat, color in zip(categories, colors):
            st.markdown(f'<div style="background-color: {color}; padding: 5px; margin: 2px; border-radius: 3px;">{cat}</div>', 
                       unsafe_allow_html=True)

    # Time series charts
    st.header("📈 Historical Trends")

    if len(sensor_data) > 1:
        time_series_fig = dashboard.create_time_series_chart(sensor_data)
        st.plotly_chart(time_series_fig, use_container_width=True)
    else:
        st.info("Not enough historical data for trend analysis.")

    # Sensor status
    st.header("📡 Sensor Network Status")

    sensor_summary = sensor_data.groupby('sensor_id').agg({
        'timestamp': 'max',
        'pm25_raw': 'mean',
        'pm10_raw': 'mean',
        'latitude': 'first',
        'longitude': 'first'
    }).reset_index()

    sensor_summary['last_seen'] = pd.to_datetime(sensor_summary['timestamp'])
    sensor_summary['status'] = sensor_summary['last_seen'].apply(
        lambda x: "🟢 Active" if (datetime.now() - x.replace(tzinfo=None)).total_seconds() < 3600 else "🔴 Inactive"
    )

    st.dataframe(sensor_summary[['sensor_id', 'status', 'pm25_raw', 'pm10_raw', 'last_seen']], 
                use_container_width=True)

    # Auto-refresh
    if st.sidebar.button("🔄 Refresh Data"):
        st.rerun()

    # Footer
    st.markdown("---")
    st.markdown("*VayuNet Dashboard - Powered by AI & IoT for Cleaner Air*")

if __name__ == "__main__":
    main()