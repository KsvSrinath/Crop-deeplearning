from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
from flask import Flask, render_template, request
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

app = Flask(__name__)

# Load the dataset
crop_data = pd.read_csv('crop_data.csv')

# Extract unique soil types and climates
soil_types = sorted(crop_data['Soil_Type'].unique())
climate_types = sorted(crop_data['Climate'].unique())

# Market and harvest intelligence (relative indices)
CROP_METADATA = {
    'apple': {'market_price_index': 1.20, 'harvest_duration_days': 180},
    'banana': {'market_price_index': 0.95, 'harvest_duration_days': 270},
    'blackgram': {'market_price_index': 0.88, 'harvest_duration_days': 110},
    'chickpea': {'market_price_index': 0.90, 'harvest_duration_days': 120},
    'coffee': {'market_price_index': 1.30, 'harvest_duration_days': 210},
    'coconut': {'market_price_index': 1.05, 'harvest_duration_days': 365},
    'cotton': {'market_price_index': 1.00, 'harvest_duration_days': 160},
    'grapes': {'market_price_index': 1.15, 'harvest_duration_days': 150},
    'jute': {'market_price_index': 0.75, 'harvest_duration_days': 140},
    'kidneybeans': {'market_price_index': 0.92, 'harvest_duration_days': 135},
    'lentil': {'market_price_index': 0.86, 'harvest_duration_days': 125},
    'maize': {'market_price_index': 0.82, 'harvest_duration_days': 110},
    'mango': {'market_price_index': 1.18, 'harvest_duration_days': 210},
    'mothbeans': {'market_price_index': 0.78, 'harvest_duration_days': 95},
    'mungbean': {'market_price_index': 0.82, 'harvest_duration_days': 100},
    'muskmelon': {'market_price_index': 0.87, 'harvest_duration_days': 80},
    'orange': {'market_price_index': 1.08, 'harvest_duration_days': 210},
    'papaya': {'market_price_index': 1.00, 'harvest_duration_days': 180},
    'pigeonpeas': {'market_price_index': 0.85, 'harvest_duration_days': 150},
    'pomegranate': {'market_price_index': 1.22, 'harvest_duration_days': 200},
    'rice': {'market_price_index': 0.80, 'harvest_duration_days': 150},
    'watermelon': {'market_price_index': 0.84, 'harvest_duration_days': 75},
    'wheat': {'market_price_index': 0.78, 'harvest_duration_days': 130}
}

ECONOMIC_WEIGHT = 0.6
HARVEST_WEIGHT = 0.4

# Preprocess the data (exact column names from dataset)
features = ['pH', 'Nitrogen', 'Phosphorus', 'Potassium', 'Temperature', 'Humidity', 'Rainfall']
X = crop_data[features]
y = crop_data['Crop_Type']

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Scale features for MLP
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Calculate prior distribution from training data
crop_distribution = crop_data['Crop_Type'].value_counts(normalize=True).sort_index()
prior_probs = np.array([crop_distribution.get(crop, 0.01) for crop in label_encoder.classes_])

# Train the MLP model
model = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42
)
model.fit(X_scaled, y_encoded)

def apply_temperature_scaling(probabilities, temperature=1.8):
    """
    Apply temperature scaling to soften probabilities.
    Higher temperature (>1) makes probabilities more uniform.
    Lower temperature (<1) makes probabilities more extreme.
    """
    # Avoid division by zero and log(0)
    eps = 1e-10
    probabilities = np.array(probabilities) + eps
    
    # Apply temperature scaling
    scaled_logits = np.log(probabilities) / temperature
    scaled_probs = np.exp(scaled_logits)
    
    # Re-normalize to sum to 1
    scaled_probs = scaled_probs / np.sum(scaled_probs)
    
    return scaled_probs

def blend_with_prior(model_probs, prior_probs, alpha=0.15):
    """
    Blend model predictions with prior distribution.
    alpha=0: use only model, alpha=1: use only prior
    """
    blended = (1 - alpha) * model_probs + alpha * prior_probs
    blended = blended / np.sum(blended)  # Renormalize
    return blended

def calculate_prediction_uncertainty(input_features_scaled):
    """
    Calculate uncertainty based on how extreme the input features are.
    Returns value between 0 (certain) and 1 (uncertain).
    """
    # Get original scale features
    input_features = scaler.inverse_transform(input_features_scaled)[0]
    
    # Get training data statistics
    training_data = scaler.inverse_transform(X_scaled)
    
    uncertainty_score = 0
    for i, (feature, value) in enumerate(zip(features, input_features)):
        # Calculate how far from mean (in standard deviations)
        mean_val = np.mean(training_data[:, i])
        std_val = np.std(training_data[:, i])
        
        if std_val > 0:
            z_score = abs(value - mean_val) / std_val
            # Uncertainty increases with distance from mean
            # After 2 standard deviations, uncertainty increases faster
            if z_score < 2:
                feature_uncertainty = z_score / 4
            else:
                feature_uncertainty = 0.5 + (z_score - 2) / 10
            
            uncertainty_score += min(1.0, feature_uncertainty)
    
    # Average and normalize uncertainty
    avg_uncertainty = uncertainty_score / len(features)
    return min(0.8, avg_uncertainty)  # Cap at 0.8 to never be completely uncertain

def soften_probabilities(probabilities, min_prob=0.02):
    """
    Ensure no probability is too low or too high for display.
    """
    probs = np.array(probabilities)
    
    # Add minimum probability to prevent zeros
    probs = probs * (1 - min_prob * len(probs)) + min_prob
    
    # Cap maximum probability to prevent 100% confidence
    max_cap = 0.75  # Changed from 0.85 to 0.75 for more realistic spread
    max_idx = np.argmax(probs)
    if probs[max_idx] > max_cap:
        excess = probs[max_idx] - max_cap
        probs[max_idx] = max_cap
        # Distribute excess proportionally to other probabilities
        other_probs = probs[np.arange(len(probs)) != max_idx]
        other_sum = np.sum(other_probs)
        if other_sum > 0:
            probs[np.arange(len(probs)) != max_idx] += excess * (other_probs / other_sum)
    
    # Renormalize
    probs = probs / np.sum(probs)
    return probs

def _clean_satellite_value(raw_value):
    """Return a sanitized float for satellite inputs, or None when unusable."""
    if raw_value is None:
        return None
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError):
        return None

    # NASA POWER flags missing samples with large sentinels (e.g. -999, -9999).
    if abs(numeric) >= 900:
        return None

    return round(numeric, 2)

def fetch_satellite_snapshot(latitude: float, longitude: float):
    """Retrieve recent NASA POWER data for the supplied location."""
    try:
        target_day = datetime.utcnow().date()
        start_day = target_day - timedelta(days=5)

        target_key = target_day.strftime('%Y%m%d')
        params = {
            'parameters': 'T2M,RH2M,PRECTOTCORR',
            'community': 'AG',
            'longitude': longitude,
            'latitude': latitude,
            'start': start_day.strftime('%Y%m%d'),
            'end': target_key,
            'format': 'JSON'
        }
        response = requests.get('https://power.larc.nasa.gov/api/temporal/daily/point', params=params, timeout=10)
        response.raise_for_status()
        payload = response.json().get('properties', {}).get('parameter', {})
        if not payload:
            return {'error': 'Satellite data currently unavailable for this location.'}

        temperature_series = payload.get('T2M', {})
        humidity_series = payload.get('RH2M', {})
        precipitation_series = payload.get('PRECTOTCORR', {})

        latest_key = None
        temperature = humidity = precipitation = None
        day_keys = set(temperature_series.keys()) | set(humidity_series.keys()) | set(precipitation_series.keys())
        for day_key in sorted(day_keys, reverse=True):
            temp_val = _clean_satellite_value(temperature_series.get(day_key))
            humid_val = _clean_satellite_value(humidity_series.get(day_key))
            precip_raw = precipitation_series.get(day_key)
            precip_val = _clean_satellite_value(precip_raw)

            if temp_val is None and humid_val is None and precip_val is None:
                continue

            latest_key = day_key
            temperature = temp_val
            humidity = humid_val
            precipitation = precip_val
            break

        if latest_key is None:
            return {'error': 'Satellite service returned only missing values for recent days.'}

        result = {
            'temperature_c': temperature,
            'relative_humidity': humidity,
            'precipitation_mm': precipitation,
            'source': 'NASA POWER',
            'acquired_on': datetime.strptime(latest_key, '%Y%m%d').strftime('%Y-%m-%d')
        }
        return result
    except requests.RequestException as exc:
        return {'error': f'Satellite service error: {exc}'}
    except ValueError:
        return {'error': 'Satellite response returned malformed values.'}

def rank_crops(probabilities):
    """Compose a top-three recommendation list blending probability, economics, and harvest cycle."""
    classes = label_encoder.classes_
    market_max = max((CROP_METADATA.get(crop.lower(), {}).get('market_price_index', 0.6) for crop in classes), default=1)
    harvest_values = [CROP_METADATA.get(crop.lower(), {}).get('harvest_duration_days') for crop in classes if CROP_METADATA.get(crop.lower(), {}).get('harvest_duration_days')]
    harvest_min = min(harvest_values) if harvest_values else 60
    harvest_max = max(harvest_values) if harvest_values else 200

    ranked = []
    for crop_name, probability in zip(classes, probabilities):
        metadata = CROP_METADATA.get(crop_name.lower(), {})
        market_index = metadata.get('market_price_index', 0.6)
        harvest_days = metadata.get('harvest_duration_days', 150)

        economic_norm = market_index / market_max if market_max else market_index
        if harvest_max == harvest_min:
            harvest_norm = 1.0
        else:
            harvest_norm = 1 - ((harvest_days - harvest_min) / (harvest_max - harvest_min))
            harvest_norm = max(0, min(1, harvest_norm))

        composite = probability * ((ECONOMIC_WEIGHT * economic_norm) + (HARVEST_WEIGHT * harvest_norm))
        expected_return_index = probability * market_index

        ranked.append({
            'name': crop_name,
            'probability': round(float(probability), 4),
            'market_price_index': market_index,
            'harvest_duration_days': harvest_days,
            'economic_contribution': round(economic_norm, 3),
            'harvest_contribution': round(harvest_norm, 3),
            'composite_score': round(float(composite), 4),
            'expected_return_index': round(float(expected_return_index), 4)
        })

    ranked.sort(key=lambda item: item['composite_score'], reverse=True)
    return ranked[:3]

@app.route('/')
def index():
    return render_template('index.html', soil_types=soil_types, climate_types=climate_types)

@app.route('/predict', methods=['POST'])
def predict():
    soil_type = request.form['soil_type']
    climate = request.form['climate']

    ph = float(request.form['ph'])
    nitrogen = float(request.form['nitrogen'])
    phosphorus = float(request.form['phosphorus'])
    potassium = float(request.form['potassium'])
    temperature = float(request.form['temperature'])
    humidity = float(request.form['humidity'])
    rainfall = float(request.form['rainfall'])

    original_inputs = {
        'pH': ph,
        'Nitrogen': nitrogen,
        'Phosphorus': phosphorus,
        'Potassium': potassium,
        'Temperature': temperature,
        'Humidity': humidity,
        'Rainfall': rainfall
    }

    latitude_raw = request.form.get('latitude')
    longitude_raw = request.form.get('longitude')
    use_satellite = request.form.get('use_satellite') == 'on'

    latitude = longitude = None
    satellite_snapshot = None
    if latitude_raw and longitude_raw:
        try:
            latitude = float(latitude_raw)
            longitude = float(longitude_raw)
        except ValueError:
            if use_satellite:
                satellite_snapshot = {'error': 'Latitude and longitude must be numeric values.'}

    if use_satellite and satellite_snapshot is None:
        if latitude is None or longitude is None:
            satellite_snapshot = {'error': 'Provide both latitude and longitude to pull satellite data.'}
        else:
            satellite_snapshot = fetch_satellite_snapshot(latitude, longitude)
            if satellite_snapshot and not satellite_snapshot.get('error'):
                if satellite_snapshot.get('temperature_c') is not None:
                    temperature = satellite_snapshot['temperature_c']
                if satellite_snapshot.get('relative_humidity') is not None:
                    humidity = satellite_snapshot['relative_humidity']
                if satellite_snapshot.get('precipitation_mm') is not None:
                    rainfall = satellite_snapshot['precipitation_mm']

    # Prepare input data for the model (with any satellite adjustments applied)
    input_data = [[ph, nitrogen, phosphorus, potassium, temperature, humidity, rainfall]]
    input_data_scaled = scaler.transform(input_data)

    # Get raw probabilities from model
    raw_probabilities = model.predict_proba(input_data_scaled)[0]
    
    # Calculate prediction uncertainty
    uncertainty = calculate_prediction_uncertainty(input_data_scaled)
    
    # Apply temperature scaling to soften extreme probabilities
    softened_probs = apply_temperature_scaling(raw_probabilities, temperature=1.8)
    
    # Blend with prior distribution for more realism
    blended_probs = blend_with_prior(softened_probs, prior_probs, alpha=0.15)
    
    # If high uncertainty, flatten probabilities more
    if uncertainty > 0.4:
        # More uncertainty = more uniform distribution
        flatten_factor = min(0.5, uncertainty * 0.6)
        uniform_probs = np.ones_like(blended_probs) / len(blended_probs)
        final_probs = (1 - flatten_factor) * blended_probs + flatten_factor * uniform_probs
    else:
        final_probs = blended_probs
    
    # Apply final softening to ensure realistic distribution
    final_probs = soften_probabilities(final_probs, min_prob=0.02)
    
    # Rank crops with realistic probabilities
    ranked_crops = rank_crops(final_probs)

    if ranked_crops:
        primary_crop = ranked_crops[0]['name']
    else:
        primary_index = int(np.argmax(final_probs))
        primary_crop = label_encoder.inverse_transform([primary_index])[0]

    predicted_crop_data = crop_data[crop_data['Crop_Type'] == primary_crop]

    soil_match = predicted_crop_data[predicted_crop_data['Soil_Type'] == soil_type]
    if soil_match.empty:
        reference_row = predicted_crop_data[features].mean(numeric_only=True)
    else:
        reference_row = soil_match[features].mean(numeric_only=True)

    reference_values = {}
    for feature in features:
        value = reference_row.get(feature, np.nan) if isinstance(reference_row, pd.Series) else np.nan
        reference_values[feature] = None if pd.isna(value) else float(value)

    user_inputs = {
        'pH': ph,
        'Nitrogen': nitrogen,
        'Phosphorus': phosphorus,
        'Potassium': potassium,
        'Temperature': temperature,
        'Humidity': humidity,
        'Rainfall': rainfall
    }

    yield_percentage = {}
    for feature, user_value in user_inputs.items():
        reference_value = reference_values.get(feature)
        if reference_value in (None, 0):
            yield_percentage[feature] = 0
            continue

        ratio = (user_value / reference_value) * 100
        yield_percentage[feature] = max(0, min(100, ratio))

    total_yield_percentage = np.mean(list(yield_percentage.values())) if yield_percentage else 0

    crop_values = [reference_values.get(feature) for feature in features]
    user_values = [user_inputs[feature] for feature in features]

    return render_template(
        'result.html',
        predicted_crop=primary_crop,
        soil_type=soil_type,
        climate=climate,
        total_yield_percentage=total_yield_percentage,
        yield_percentage=yield_percentage,
        numeric_features=features,
        user_values=user_values,
        crop_values=crop_values,
        reference_values=reference_values,
        user_inputs=user_inputs,
        original_inputs=original_inputs,
        ranked_crops=ranked_crops,
        probabilities=final_probs.tolist(),
        prediction_uncertainty=round(float(uncertainty), 3),
        satellite_snapshot=satellite_snapshot,
        latitude=latitude,
        longitude=longitude,
        use_satellite=use_satellite
    )

if __name__ == '__main__':
    app.run(debug=True)
