import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import joblib
import os

class VayuNetLSTMModel:
    """
    VayuNet LSTM Model for hyperlocal air quality prediction
    Optimized for Gurugram air quality patterns
    """

    def __init__(self, sequence_length=24, target_column='PM2_5'):
        self.sequence_length = sequence_length
        self.target_column = target_column
        self.model = None
        self.scaler = MinMaxScaler()
        self.target_scaler = MinMaxScaler()
        self.feature_columns = []
        self.training_history = None

    def prepare_sequences(self, df, feature_columns, target_column='PM2_5'):
        """Prepare sequences for LSTM training"""
        print(f"Preparing sequences with length {self.sequence_length}...")

        # Store feature columns
        self.feature_columns = feature_columns

        # Prepare data by station to maintain temporal continuity
        X_sequences = []
        y_sequences = []

        # Process each station separately
        for station in df['station_mid'].unique():
            station_data = df[df['station_mid'] == station].copy()
            station_data = station_data.sort_values('local_time').reset_index(drop=True)

            # Skip stations with insufficient data
            if len(station_data) < self.sequence_length + 1:
                continue

            # Extract features and target
            features = station_data[feature_columns].values
            target = station_data[target_column].values

            # Normalize features
            features_scaled = self.scaler.fit_transform(features)
            target_scaled = self.target_scaler.fit_transform(target.reshape(-1, 1)).flatten()

            # Create sequences
            for i in range(len(features_scaled) - self.sequence_length):
                X_sequences.append(features_scaled[i:(i + self.sequence_length)])
                y_sequences.append(target_scaled[i + self.sequence_length])

        X = np.array(X_sequences)
        y = np.array(y_sequences)

        print(f"Created {len(X)} sequences with shape {X.shape}")
        return X, y

    def build_model(self, input_shape):
        """Build VayuNet LSTM architecture"""
        print(f"Building LSTM model with input shape {input_shape}...")

        model = Sequential([
            # First LSTM layer
            LSTM(128, return_sequences=True, input_shape=input_shape, 
                 dropout=0.2, recurrent_dropout=0.2),
            BatchNormalization(),

            # Second LSTM layer
            LSTM(64, return_sequences=True, 
                 dropout=0.2, recurrent_dropout=0.2),
            BatchNormalization(),

            # Third LSTM layer
            LSTM(32, return_sequences=False, 
                 dropout=0.2, recurrent_dropout=0.2),
            BatchNormalization(),

            # Dense layers
            Dense(50, activation='relu'),
            Dropout(0.3),
            Dense(25, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='linear')  # Output layer for regression
        ])

        # Compile model
        optimizer = Adam(learning_rate=0.001)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )

        self.model = model
        print("Model built successfully!")
        print(model.summary())

        return model

    def train_model(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """Train the LSTM model"""
        print("Starting model training...")

        # Callbacks for better training
        callbacks = [
            EarlyStopping(
                monitor='val_loss', 
                patience=15, 
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                'vayunet_best_model.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            )
        ]

        # Train model
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )

        self.training_history = history
        print("Training completed!")

        return history

    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        print("Evaluating model performance...")

        # Make predictions
        y_pred_scaled = self.model.predict(X_test)

        # Inverse transform predictions and actual values
        y_pred = self.target_scaler.inverse_transform(y_pred_scaled)
        y_actual = self.target_scaler.inverse_transform(y_test.reshape(-1, 1))

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
        mae = mean_absolute_error(y_actual, y_pred)
        r2 = r2_score(y_actual, y_pred)

        # Calculate percentage accuracy
        mape = np.mean(np.abs((y_actual - y_pred) / y_actual)) * 100

        print(f"\nModel Performance Metrics:")
        print(f"RMSE: {rmse:.2f} μg/m³")
        print(f"MAE: {mae:.2f} μg/m³")
        print(f"R²: {r2:.3f}")
        print(f"MAPE: {mape:.2f}%")

        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'mape': mape,
            'y_pred': y_pred,
            'y_actual': y_actual
        }

    def predict_realtime(self, recent_data, feature_columns):
        """Make real-time predictions for hyperlocal air quality"""
        if self.model is None:
            raise ValueError("Model not trained yet. Please train the model first.")

        # Prepare the input sequence
        features = recent_data[feature_columns].values

        # Check if we have enough data points
        if len(features) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} data points for prediction")

        # Take the last sequence_length points
        sequence = features[-self.sequence_length:]

        # Scale the sequence
        sequence_scaled = self.scaler.transform(sequence)

        # Reshape for prediction
        X_input = sequence_scaled.reshape(1, self.sequence_length, -1)

        # Make prediction
        pred_scaled = self.model.predict(X_input)

        # Inverse transform prediction
        prediction = self.target_scaler.inverse_transform(pred_scaled)[0][0]

        return prediction

    def predict_hyperlocal_grid(self, grid_points, base_features):
        """Generate predictions for hyperlocal grid points"""
        predictions = []

        for lat, lon in grid_points:
            # Create feature vector for this location
            location_features = base_features.copy()
            location_features['latitude'] = lat
            location_features['longitude'] = lon

            # Calculate distance from center
            location_features['dist_from_center'] = np.sqrt(
                (lat - 28.4595)**2 + (lon - 77.0266)**2
            ) * 111

            # Create sequence (repeat current features for sequence length)
            feature_sequence = np.tile(
                np.array(list(location_features.values())), 
                (self.sequence_length, 1)
            )

            # Scale and predict
            sequence_scaled = self.scaler.transform(feature_sequence)
            X_input = sequence_scaled.reshape(1, self.sequence_length, -1)
            pred_scaled = self.model.predict(X_input)
            prediction = self.target_scaler.inverse_transform(pred_scaled)[0][0]

            predictions.append(prediction)

        return np.array(predictions)

    def plot_training_history(self):
        """Plot training history"""
        if self.training_history is None:
            print("No training history available")
            return

        history = self.training_history.history

        plt.figure(figsize=(12, 4))

        # Plot loss
        plt.subplot(1, 2, 1)
        plt.plot(history['loss'], label='Training Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        # Plot MAE
        plt.subplot(1, 2, 2)
        plt.plot(history['mae'], label='Training MAE')
        plt.plot(history['val_mae'], label='Validation MAE')
        plt.title('Model MAE')
        plt.xlabel('Epoch')
        plt.ylabel('MAE')
        plt.legend()

        plt.tight_layout()
        plt.savefig('vayunet_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_model(self, model_path='vayunet_lstm_model'):
        """Save the complete model and scalers"""
        if self.model is None:
            print("No model to save")
            return

        # Create directory if it doesn't exist
        os.makedirs(model_path, exist_ok=True)

        # Save model
        self.model.save(os.path.join(model_path, 'lstm_model.h5'))

        # Save scalers
        joblib.dump(self.scaler, os.path.join(model_path, 'feature_scaler.pkl'))
        joblib.dump(self.target_scaler, os.path.join(model_path, 'target_scaler.pkl'))

        # Save feature columns
        pd.Series(self.feature_columns).to_csv(
            os.path.join(model_path, 'feature_columns.csv'), 
            index=False
        )

        print(f"Model saved to {model_path}")

    def load_model(self, model_path='vayunet_lstm_model'):
        """Load the complete model and scalers"""
        try:
            # Load model
            self.model = tf.keras.models.load_model(
                os.path.join(model_path, 'lstm_model.h5')
            )

            # Load scalers
            self.scaler = joblib.load(os.path.join(model_path, 'feature_scaler.pkl'))
            self.target_scaler = joblib.load(os.path.join(model_path, 'target_scaler.pkl'))

            # Load feature columns
            self.feature_columns = pd.read_csv(
                os.path.join(model_path, 'feature_columns.csv')
            ).iloc[:, 0].tolist()

            print(f"Model loaded from {model_path}")

        except Exception as e:
            print(f"Error loading model: {e}")

# Training pipeline example
def train_vayunet_model(processed_data, target_column='PM2_5'):
    """Complete training pipeline for VayuNet LSTM model"""

    print("="*50)
    print("VayuNet LSTM Model Training Pipeline")
    print("="*50)

    # Initialize model
    model = VayuNetLSTMModel(sequence_length=24, target_column=target_column)

    # Define feature columns (modify based on your processed data)
    feature_columns = [
        'PM2_5', 'PM10', 'CO2', 'latitude', 'longitude', 'ht',
        'hour', 'day_of_week', 'month', 'is_weekend', 
        'is_morning_rush', 'is_evening_rush', 'season',
        'PM2_5_lag_1h', 'PM2_5_lag_3h', 'PM2_5_lag_6h', 'PM2_5_lag_12h',
        'PM2_5_ma_3h', 'PM2_5_ma_6h', 'PM2_5_ma_12h', 'PM2_5_ma_24h',
        'dist_from_center'
    ]

    # Filter available columns
    available_features = [col for col in feature_columns if col in processed_data.columns]
    print(f"Using {len(available_features)} features for training")

    # Prepare sequences
    X, y = model.prepare_sequences(processed_data, available_features, target_column)

    # Temporal split (80% train, 10% val, 10% test)
    train_size = int(0.8 * len(X))
    val_size = int(0.1 * len(X))

    X_train = X[:train_size]
    y_train = y[:train_size]
    X_val = X[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    X_test = X[train_size+val_size:]
    y_test = y[train_size+val_size:]

    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")

    # Build and train model
    model.build_model(input_shape=(X.shape[1], X.shape[2]))
    history = model.train_model(X_train, y_train, X_val, y_val, epochs=100, batch_size=32)

    # Evaluate model
    results = model.evaluate_model(X_test, y_test)

    # Plot training history
    model.plot_training_history()

    # Save model
    model.save_model('vayunet_lstm_model')

    return model, results
