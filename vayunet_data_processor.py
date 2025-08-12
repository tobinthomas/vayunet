import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

class VayuNetDataProcessor:
    """
    VayuNet Data Processor for Air View+ Clear Skies Dataset
    Handles data loading, preprocessing, and feature engineering
    """

    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.processed_data = None
        self.scaler = MinMaxScaler()
        self.gurugram_bounds = {
            'lat_min': 28.4, 'lat_max': 28.5,
            'lon_min': 77.0, 'lon_max': 77.1
        }

    def load_data(self):
        """Load and validate Air View+ Clear Skies dataset"""
        try:
            # Handle both CSV and Excel formats
            if self.dataset_path.endswith('.xlsx') or self.dataset_path.endswith('.xls'):
                df = pd.read_excel(self.dataset_path)
            else:
                df = pd.read_csv(self.dataset_path)

            print(f"Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")

            # Convert timestamp to datetime
            df['local_time'] = pd.to_datetime(df['local_time'])

            # Sort by time for time series analysis
            df = df.sort_values('local_time').reset_index(drop=True)

            return df

        except Exception as e:
            print(f"Error loading dataset: {e}")
            return None

    def validate_and_clean_data(self, df):
        """Validate and clean Gurugram air quality data"""
        print("Starting data validation and cleaning...")

        # Check coordinate bounds for Gurugram
        valid_coords = (
            (df['latitude'] >= self.gurugram_bounds['lat_min']) & 
            (df['latitude'] <= self.gurugram_bounds['lat_max']) &
            (df['longitude'] >= self.gurugram_bounds['lon_min']) & 
            (df['longitude'] <= self.gurugram_bounds['lon_max'])
        )

        # Check pollutant ranges (remove extreme outliers)
        valid_pm25 = (df['PM2_5'] >= 0) & (df['PM2_5'] <= 1000)
        valid_pm10 = (df['PM10'] >= 0) & (df['PM10'] <= 2000)
        valid_co2 = (df['CO2'] >= 300) & (df['CO2'] <= 2000)  # Typical outdoor CO2 range

        # Apply all filters
        valid_data = valid_coords & valid_pm25 & valid_pm10 & valid_co2
        clean_df = df[valid_data].copy()

        print(f"Data cleaning complete:")
        print(f"  - Original rows: {len(df)}")
        print(f"  - Valid rows: {len(clean_df)}")
        print(f"  - Removed: {len(df) - len(clean_df)} rows ({(len(df) - len(clean_df))/len(df)*100:.1f}%)")

        return clean_df

    def create_temporal_features(self, df):
        """Create time-based features for LSTM models"""
        print("Creating temporal features...")

        df = df.copy()

        # Basic time features
        df['hour'] = df['local_time'].dt.hour
        df['day_of_week'] = df['local_time'].dt.dayofweek
        df['month'] = df['local_time'].dt.month
        df['day_of_year'] = df['local_time'].dt.dayofyear
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

        # Rush hour indicators (important for Gurugram traffic pollution)
        df['is_morning_rush'] = ((df['hour'] >= 7) & (df['hour'] <= 10)).astype(int)
        df['is_evening_rush'] = ((df['hour'] >= 17) & (df['hour'] <= 20)).astype(int)

        # Seasonal indicators for Gurugram climate patterns
        df['season'] = df['month'].map({
            12: 0, 1: 0, 2: 0,  # Winter (high pollution)
            3: 1, 4: 1, 5: 1,   # Spring (moderate)
            6: 2, 7: 2, 8: 2,   # Monsoon (low pollution)
            9: 3, 10: 3, 11: 3  # Post-monsoon (increasing pollution)
        })

        # Cyclical encoding for time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        return df

    def create_lag_features(self, df, target_cols=['PM2_5', 'PM10', 'CO2']):
        """Create lag features for time series prediction"""
        print("Creating lag features...")

        df = df.copy()
        lags = [1, 3, 6, 12, 24]  # 1h, 3h, 6h, 12h, 24h lags

        # Sort by station and time to ensure proper lag calculation
        df = df.sort_values(['station_mid', 'local_time']).reset_index(drop=True)

        for col in target_cols:
            for lag in lags:
                df[f'{col}_lag_{lag}h'] = df.groupby('station_mid')[col].shift(lag)

        # Rolling statistics (moving averages and std)
        windows = [3, 6, 12, 24]
        for col in target_cols:
            for window in windows:
                df[f'{col}_ma_{window}h'] = df.groupby('station_mid')[col].rolling(window=window, min_periods=1).mean().values
                df[f'{col}_std_{window}h'] = df.groupby('station_mid')[col].rolling(window=window, min_periods=1).std().values

        return df

    def create_spatial_features(self, df):
        """Create spatial features for geospatial modeling"""
        print("Creating spatial features...")

        df = df.copy()

        # Distance from city center (Cyber City, Gurugram)
        city_center_lat, city_center_lon = 28.4595, 77.0266

        df['dist_from_center'] = np.sqrt(
            (df['latitude'] - city_center_lat)**2 + 
            (df['longitude'] - city_center_lon)**2
        ) * 111  # Approximate km per degree

        # Create spatial zones
        df['zone'] = pd.cut(df['dist_from_center'], 
                           bins=[0, 5, 10, 15, float('inf')],
                           labels=['Central', 'Inner', 'Middle', 'Outer'])

        # One-hot encode zones
        zone_dummies = pd.get_dummies(df['zone'], prefix='zone')
        df = pd.concat([df, zone_dummies], axis=1)

        return df

    def handle_missing_values(self, df):
        """Handle missing values using interpolation"""
        print("Handling missing values...")

        # Check missing values
        missing_summary = df.isnull().sum()
        print("Missing values summary:")
        for col, count in missing_summary.items():
            if count > 0:
                print(f"  {col}: {count} ({count/len(df)*100:.1f}%)")

        # Forward fill then backward fill for time series
        time_series_cols = ['PM2_5', 'PM10', 'CO2'] + [col for col in df.columns if 'lag' in col or 'ma' in col]
        for col in time_series_cols:
            if col in df.columns:
                df[col] = df.groupby('station_mid')[col].fillna(method='ffill').fillna(method='bfill')

        # Fill remaining missing values with median for numerical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())

        return df

    def process_complete_pipeline(self):
        """Complete data processing pipeline"""
        print("="*50)
        print("VayuNet Data Processing Pipeline")
        print("="*50)

        # Load data
        df = self.load_data()
        if df is None:
            return None

        # Clean and validate
        df = self.validate_and_clean_data(df)

        # Create features
        df = self.create_temporal_features(df)
        df = self.create_lag_features(df)
        df = self.create_spatial_features(df)

        # Handle missing values
        df = self.handle_missing_values(df)

        # Store processed data
        self.processed_data = df

        print(f"\nProcessing complete! Final dataset shape: {df.shape}")
        print(f"Date range: {df['local_time'].min()} to {df['local_time'].max()}")
        print(f"Number of stations: {df['station_mid'].nunique()}")

        return df

    def get_model_features(self):
        """Get feature columns for model training"""
        feature_cols = [
            # Original features
            'PM2_5', 'PM10', 'CO2', 'latitude', 'longitude', 'ht',

            # Temporal features
            'hour', 'day_of_week', 'month', 'is_weekend', 
            'is_morning_rush', 'is_evening_rush', 'season',
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'month_sin', 'month_cos',

            # Lag features
            'PM2_5_lag_1h', 'PM2_5_lag_3h', 'PM2_5_lag_6h', 'PM2_5_lag_12h', 'PM2_5_lag_24h',
            'PM10_lag_1h', 'PM10_lag_3h', 'PM10_lag_6h', 'PM10_lag_12h', 'PM10_lag_24h',
            'CO2_lag_1h', 'CO2_lag_3h', 'CO2_lag_6h', 'CO2_lag_12h', 'CO2_lag_24h',

            # Rolling features
            'PM2_5_ma_3h', 'PM2_5_ma_6h', 'PM2_5_ma_12h', 'PM2_5_ma_24h',
            'PM10_ma_3h', 'PM10_ma_6h', 'PM10_ma_12h', 'PM10_ma_24h',

            # Spatial features
            'dist_from_center', 'zone_Central', 'zone_Inner', 'zone_Middle', 'zone_Outer'
        ]

        # Return only columns that exist in processed data
        if self.processed_data is not None:
            available_features = [col for col in feature_cols if col in self.processed_data.columns]
            return available_features
        return feature_cols