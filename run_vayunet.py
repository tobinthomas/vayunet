import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

# Import VayuNet modules
from vayunet_data_processor import VayuNetDataProcessor
from vayunet_lstm_model import VayuNetLSTMModel, train_vayunet_model
from vayunet_iot_integration import VayuNetIoTSensorFusion

def main_vayunet_pipeline(dataset_path):
    '''
    Complete VayuNet pipeline for hyperlocal air quality prediction

    Args:
        dataset_path: Path to Air View+ Clear Skies dataset
    '''

    print("="*60)
    print("🌬️  VAYUNET - AI-GEOSPATIAL AIR QUALITY NETWORK")
    print("   Hyperlocal Air Quality Prediction for Gurugram")
    print("="*60)

    # Step 1: Data Processing
    print("\n📊 STEP 1: Data Processing & Feature Engineering")
    print("-" * 50)

    processor = VayuNetDataProcessor(dataset_path)
    processed_data = processor.process_complete_pipeline()

    if processed_data is None:
        print("❌ Error: Failed to process dataset")
        return None

    print(f"✅ Dataset processed successfully: {processed_data.shape[0]} rows")

    # Step 2: Model Training
    print("\n🤖 STEP 2: LSTM Model Training")
    print("-" * 50)

    # Get available features
    feature_columns = processor.get_model_features()
    print(f"📈 Using {len(feature_columns)} features for training")

    # Filter data for model training (remove rows with too many NaNs)
    model_data = processed_data.dropna(subset=feature_columns[:10])  # Keep rows with main features

    if len(model_data) < 100:
        print("❌ Error: Insufficient data for model training")
        return None

    # Train LSTM model
    lstm_model = VayuNetLSTMModel(sequence_length=24, target_column='PM2_5')

    # Prepare sequences
    X, y = lstm_model.prepare_sequences(model_data, feature_columns, 'PM2_5')

    if len(X) == 0:
        print("❌ Error: No sequences created for training")
        return None

    print(f"📊 Created {len(X)} training sequences")

    # Split data (temporal split)
    train_size = int(0.8 * len(X))
    val_size = int(0.1 * len(X))

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    X_test = X[train_size+val_size:]
    y_test = y[train_size+val_size:]

    print(f"🏋️ Training set: {X_train.shape[0]} sequences")
    print(f"🔍 Validation set: {X_val.shape[0]} sequences")
    print(f"📝 Test set: {X_test.shape[0]} sequences")

    # Build and train model
    lstm_model.build_model(input_shape=(X.shape[1], X.shape[2]))

    print("🚀 Starting model training...")
    history = lstm_model.train_model(X_train, y_train, X_val, y_val, epochs=50, batch_size=32)

    # Evaluate model
    results = lstm_model.evaluate_model(X_test, y_test)

    print("\n📊 Model Performance:")
    print(f"   RMSE: {results['rmse']:.2f} μg/m³")
    print(f"   MAE: {results['mae']:.2f} μg/m³")
    print(f"   R²: {results['r2']:.3f}")
    print(f"   MAPE: {results['mape']:.2f}%")

    # Save model
    lstm_model.save_model('vayunet_model')
    print("✅ Model saved successfully")

    # Step 3: IoT Integration Setup
    print("\n📡 STEP 3: IoT Sensor Network Setup")
    print("-" * 50)

    # Initialize IoT fusion system
    iot_fusion = VayuNetIoTSensorFusion()

    # Register sample sensors (replace with actual sensor locations)
    sample_sensors = [
        {'id': 'VAYUNET_001', 'lat': 28.4595, 'lon': 77.0266, 'location': 'Cyber City'},
        {'id': 'VAYUNET_002', 'lat': 28.4420, 'lon': 77.0289, 'location': 'DLF Phase 1'},
        {'id': 'VAYUNET_003', 'lat': 28.4750, 'lon': 77.0420, 'location': 'Sector 29'},
        {'id': 'VAYUNET_004', 'lat': 28.4380, 'lon': 77.0500, 'location': 'Golf Course Road'},
        {'id': 'VAYUNET_005', 'lat': 28.4680, 'lon': 77.0180, 'location': 'Udyog Vihar'}
    ]

    for sensor in sample_sensors:
        iot_fusion.register_sensor(sensor['id'], sensor['lat'], sensor['lon'])
        print(f"📍 Registered sensor {sensor['id']} at {sensor['location']}")

    # Step 4: Generate Predictions
    print("\n🔮 STEP 4: Generating Hyperlocal Predictions")
    print("-" * 50)

    # Create prediction grid for Gurugram
    lat_range = np.linspace(28.40, 28.50, 10)  # 10x10 grid
    lon_range = np.linspace(77.00, 77.10, 10)

    grid_predictions = []

    for lat in lat_range:
        for lon in lon_range:
            # Create feature vector for this location (simplified)
            base_features = {
                'PM2_5': processed_data['PM2_5'].mean(),
                'PM10': processed_data['PM10'].mean(),
                'CO2': processed_data['CO2'].mean(),
                'latitude': lat,
                'longitude': lon,
                'ht': processed_data['ht'].mean(),
                'hour': datetime.now().hour,
                'day_of_week': datetime.now().weekday(),
                'month': datetime.now().month,
                'is_weekend': 1 if datetime.now().weekday() >= 5 else 0,
                'is_morning_rush': 1 if 7 <= datetime.now().hour <= 10 else 0,
                'is_evening_rush': 1 if 17 <= datetime.now().hour <= 20 else 0,
                'season': (datetime.now().month % 12) // 3,
                'dist_from_center': np.sqrt((lat - 28.4595)**2 + (lon - 77.0266)**2) * 111
            }

            # Simple prediction based on distance from city center (placeholder)
            distance_factor = base_features['dist_from_center']
            base_pm25 = processed_data['PM2_5'].mean()
            predicted_pm25 = base_pm25 * (1 + distance_factor * 0.1)  # Simplified prediction

            aqi = iot_fusion.calculate_aqi(predicted_pm25)

            grid_predictions.append({
                'latitude': lat,
                'longitude': lon,
                'pm25_predicted': predicted_pm25,
                'aqi_predicted': aqi,
                'timestamp': datetime.now()
            })

    prediction_df = pd.DataFrame(grid_predictions)
    prediction_df.to_csv('vayunet_grid_predictions.csv', index=False)
    print(f"✅ Generated predictions for {len(grid_predictions)} grid points")

    # Step 5: Summary and Next Steps
    print("\n🎯 STEP 5: Deployment Summary")
    print("-" * 50)

    print("✅ VayuNet System Successfully Initialized!")
    print("\n📋 System Components:")
    print(f"   📊 Dataset: {processed_data.shape[0]} hourly records processed")
    print(f"   🤖 LSTM Model: Trained with RMSE {results['rmse']:.2f} μg/m³")
    print(f"   📡 IoT Network: {len(sample_sensors)} sensors registered")
    print(f"   🗺️ Coverage: {len(grid_predictions)} prediction grid points")

    print("\n🚀 Next Steps:")
    print("   1. Deploy ESP32 sensors using vayunet_esp32_sensor.ino")
    print("   2. Start IoT server: python vayunet_iot_integration.py")
    print("   3. Launch dashboard: streamlit run vayunet_dashboard.py")
    print("   4. Monitor real-time predictions and alerts")

    print("\n📁 Generated Files:")
    print("   - vayunet_model/ (trained LSTM model)")
    print("   - vayunet_grid_predictions.csv (prediction grid)")
    print("   - vayunet_sensors.db (sensor database)")

    return {
        'processed_data': processed_data,
        'lstm_model': lstm_model,
        'iot_fusion': iot_fusion,
        'predictions': prediction_df,
        'performance': results
    }

def run_example():
    '''Run example with sample data path'''

    print("🔍 VayuNet Example Run")
    print("=" * 40)

    # Check if dataset exists
    dataset_path = "Air_View+_Clear_Skies_Hourly_Dataset.xlsx"

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found: {dataset_path}")
        print("\n📥 Please ensure your Air View+ Clear Skies dataset is in the current directory")
        print("   Expected filename: Air_View+_Clear_Skies_Hourly_Dataset.xlsx")
        print("\n💡 Alternative: Update dataset_path variable with your file location")
        return

    # Run the complete pipeline
    results = main_vayunet_pipeline(dataset_path)

    if results:
        print("\n🎉 VayuNet pipeline completed successfully!")
        print("   Ready for real-time deployment in Gurugram!")
    else:
        print("\n❌ Pipeline failed. Please check your dataset and try again.")

if __name__ == "__main__":
    # Check if dataset path provided as command line argument
    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
        print(f"📂 Using dataset: {dataset_path}")
        main_vayunet_pipeline(dataset_path)
    else:
        # Run example
        run_example()