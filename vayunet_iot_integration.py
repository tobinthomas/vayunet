import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sqlite3
import threading
import time
import logging
from flask import Flask, request, jsonify
from sklearn.linear_model import LinearRegression
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VayuNetIoTSensorFusion:
    def __init__(self, database_path='vayunet_sensors.db'):
        self.database_path = database_path
        self.calibration_models = {}
        self.lstm_model = None
        self.sensor_locations = {}
        self.init_database()

    def init_database(self):
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sensor_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_id TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                latitude REAL,
                longitude REAL,
                pm25_raw REAL,
                pm10_raw REAL,
                co2_raw REAL,
                temperature REAL,
                humidity REAL,
                pm25_calibrated REAL,
                pm10_calibrated REAL,
                co2_calibrated REAL,
                data_quality INTEGER,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME NOT NULL,
                latitude REAL,
                longitude REAL,
                pm25_predicted REAL,
                pm10_predicted REAL,
                aqi_predicted INTEGER,
                prediction_confidence REAL,
                data_source TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()
        logger.info("Database initialized successfully")

    def register_sensor(self, sensor_id, latitude, longitude, sensor_type='ESP32'):
        self.sensor_locations[sensor_id] = {
            'latitude': latitude,
            'longitude': longitude,
            'sensor_type': sensor_type,
            'last_seen': None,
            'data_quality': 1.0
        }
        logger.info(f"Sensor {sensor_id} registered at ({latitude}, {longitude})")

    def receive_sensor_data(self, sensor_data):
        try:
            sensor_id = sensor_data.get('sensor_id')
            timestamp = sensor_data.get('timestamp', datetime.now().isoformat())

            if not self.validate_sensor_data(sensor_data):
                logger.warning(f"Invalid data from sensor {sensor_id}")
                return False

            self.store_sensor_data(sensor_data)
            calibrated_data = self.calibrate_sensor_readings(sensor_data)

            if sensor_id in self.sensor_locations:
                self.sensor_locations[sensor_id]['last_seen'] = datetime.now()

            logger.info(f"Data received and processed from sensor {sensor_id}")
            return calibrated_data

        except Exception as e:
            logger.error(f"Error processing sensor data: {e}")
            return False

    def validate_sensor_data(self, sensor_data):
        required_fields = ['sensor_id', 'pm25_raw', 'pm10_raw']

        for field in required_fields:
            if field not in sensor_data:
                return False

        pm25 = sensor_data.get('pm25_raw', 0)
        pm10 = sensor_data.get('pm10_raw', 0)

        if not (0 <= pm25 <= 1000):
            return False
        if not (0 <= pm10 <= 2000):
            return False

        return True

    def store_sensor_data(self, sensor_data):
        conn = sqlite3.connect(self.database_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT INTO sensor_data (
                sensor_id, timestamp, latitude, longitude,
                pm25_raw, pm10_raw, co2_raw, temperature, humidity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            sensor_data.get('sensor_id'),
            sensor_data.get('timestamp', datetime.now().isoformat()),
            sensor_data.get('latitude'),
            sensor_data.get('longitude'),
            sensor_data.get('pm25_raw'),
            sensor_data.get('pm10_raw'),
            sensor_data.get('co2_raw'),
            sensor_data.get('temperature'),
            sensor_data.get('humidity')
        ))

        conn.commit()
        conn.close()

    def calibrate_sensor_readings(self, sensor_data):
        sensor_id = sensor_data['sensor_id']
        calibrated_data = sensor_data.copy()

        if sensor_id in self.calibration_models:
            pm25_model = self.calibration_models[sensor_id].get('pm25')
            pm10_model = self.calibration_models[sensor_id].get('pm10')

            if pm25_model:
                calibrated_data['pm25_calibrated'] = pm25_model.predict([[sensor_data['pm25_raw']]])[0]

            if pm10_model:
                calibrated_data['pm10_calibrated'] = pm10_model.predict([[sensor_data['pm10_raw']]])[0]
        else:
            calibrated_data['pm25_calibrated'] = sensor_data['pm25_raw'] * 0.85
            calibrated_data['pm10_calibrated'] = sensor_data['pm10_raw'] * 0.80

        return calibrated_data

    def calculate_aqi(self, pm25_value):
        if pm25_value <= 30:
            aqi = pm25_value * 50 / 30
        elif pm25_value <= 60:
            aqi = 50 + (pm25_value - 30) * 50 / 30
        elif pm25_value <= 90:
            aqi = 100 + (pm25_value - 60) * 100 / 30
        elif pm25_value <= 120:
            aqi = 200 + (pm25_value - 90) * 100 / 30
        elif pm25_value <= 250:
            aqi = 300 + (pm25_value - 120) * 100 / 130
        else:
            aqi = 400 + (pm25_value - 250) * 100 / 130

        return min(int(aqi), 500)

# Flask API for receiving sensor data
app = Flask(__name__)
sensor_fusion = VayuNetIoTSensorFusion()

@app.route('/api/sensor-data', methods=['POST'])
def receive_sensor_data():
    try:
        sensor_data = request.get_json()
        result = sensor_fusion.receive_sensor_data(sensor_data)

        if result:
            return jsonify({
                'status': 'success',
                'message': 'Data received and processed',
                'sensor_id': sensor_data.get('sensor_id'),
                'timestamp': datetime.now().isoformat()
            }), 200
        else:
            return jsonify({
                'status': 'error',
                'message': 'Failed to process sensor data'
            }), 400

    except Exception as e:
        logger.error(f"API error: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/register-sensor', methods=['POST'])
def register_sensor():
    try:
        sensor_info = request.get_json()

        sensor_fusion.register_sensor(
            sensor_info['sensor_id'],
            sensor_info['latitude'],
            sensor_info['longitude'],
            sensor_info.get('sensor_type', 'ESP32')
        )

        return jsonify({
            'status': 'success',
            'message': 'Sensor registered successfully'
        }), 200

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)