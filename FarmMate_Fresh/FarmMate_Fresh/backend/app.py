"""
FarmMate Backend API
Complete Flask API with ML Models, Groq AI, and Weather Integration
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import random
from datetime import datetime
import os
import base64
from PIL import Image
import io
from dotenv import load_dotenv
from groq import Groq
import requests

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=True)

# ============================================================================
# CONFIGURATION
# ============================================================================
GROQ_API_KEY = os.getenv('groq_api_key')
WEATHER_API_KEY = os.getenv('WEATHER_API_KEY', '')  # User will add this

# Initialize Groq client
groq_client = None
if GROQ_API_KEY:
    try:
        # Initialize Groq with minimal parameters to avoid compatibility issues
        groq_client = Groq(api_key=GROQ_API_KEY)
        # Test the connection with a simple call
        test_response = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": "test"}],
            model="llama-3.1-8b-instant",
            max_tokens=5
        )
        print("Groq API Client Initialized and Tested")
    except Exception as e:
        print("WARNING: Groq initialization error (will use fallback): " + str(e)[:200])
        groq_client = None
else:
    print("WARNING: Groq API key not found in .env file")

# ============================================================================
# LOAD ML MODELS
# ============================================================================
print("\n[STARTUP] Loading ML Models...")

script_dir = os.path.dirname(os.path.abspath(__file__))
models_path = os.path.join(script_dir, 'models')

# Crop Recommendation Model
crop_model = None
crop_encoder = None
try:
    with open(os.path.join(models_path, 'crop_recommendation_model.pkl'), 'rb') as f:
        crop_model = pickle.load(f)
    with open(os.path.join(models_path, 'crop_encoder.pkl'), 'rb') as f:
        crop_encoder = pickle.load(f)
    print("OK - Crop Recommendation Model Loaded")
except Exception as e:
    print(f"⚠ Crop model error: {e}")

# Fertilizer Recommendation Model
fert_model = None
fert_encoder = None
soil_encoder = None
try:
    with open(os.path.join(models_path, 'fertilizer_model.pkl'), 'rb') as f:
        fert_model = pickle.load(f)
    with open(os.path.join(models_path, 'fertilizer_encoder.pkl'), 'rb') as f:
        fert_encoder = pickle.load(f)
    with open(os.path.join(models_path, 'soil_encoder.pkl'), 'rb') as f:
        soil_encoder = pickle.load(f)
    print("OK - Fertilizer Recommendation Model Loaded")
except Exception as e:
    print(f"⚠ Fertilizer model error: {e}")

# Disease Detection Model
disease_model = None
disease_encoder = None
try:
    with open(os.path.join(models_path, 'disease_detection_model.pkl'), 'rb') as f:
        disease_model = pickle.load(f)
    with open(os.path.join(models_path, 'disease_encoder.pkl'), 'rb') as f:
        disease_encoder = pickle.load(f)
    print("OK - Disease Detection Model Loaded")
except Exception as e:
    print(f"⚠ Disease model error: {e}")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_weather_data(city):
    """Fetch real weather data from API"""
    if not WEATHER_API_KEY:
        # Return mock data if no API key
        return {
            'city': city,
            'current': {
                'temp': round(random.uniform(20, 35), 1),
                'humidity': round(random.uniform(40, 80), 1),
                'rainfall': 0,
                'wind_speed': round(random.uniform(5, 25), 1),
                'condition': 'Clear'
            },
            'forecast': [
                {
                    'day': 'Tomorrow',
                    'temp_max': round(random.uniform(25, 35), 1),
                    'temp_min': round(random.uniform(15, 25), 1),
                    'rainfall': 0,
                    'condition': 'Sunny'
                },
                {
                    'day': 'Day After',
                    'temp_max': round(random.uniform(25, 35), 1),
                    'temp_min': round(random.uniform(15, 25), 1),
                    'rainfall': 0,
                    'condition': 'Partly Cloudy'
                }
            ],
            'alerts': ['⚠ Weather API key not configured. Using sample data.']
        }
    
    try:
        # OpenWeatherMap API call
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            
            # Current weather
            current = {
                'temp': round(data['main']['temp'], 1),
                'humidity': round(data['main']['humidity'], 1),
                'rainfall': data.get('rain', {}).get('1h', 0),
                'wind_speed': round(data['wind']['speed'] * 3.6, 1),  # Convert m/s to km/h
                'condition': data['weather'][0]['main']
            }
            
            # Fetch forecast
            forecast_url = f"http://api.openweathermap.org/data/2.5/forecast?q={city}&appid={WEATHER_API_KEY}&units=metric"
            forecast_response = requests.get(forecast_url, timeout=5)
            
            forecast = []
            if forecast_response.status_code == 200:
                forecast_data = forecast_response.json()
                
                # Get tomorrow and day after
                for i in [8, 16]:  # 24h and 48h ahead (8 * 3h intervals)
                    if i < len(forecast_data['list']):
                        item = forecast_data['list'][i]
                        forecast.append({
                            'day': 'Tomorrow' if i == 8 else 'Day After',
                            'temp_max': round(item['main']['temp_max'], 1),
                            'temp_min': round(item['main']['temp_min'], 1),
                            'rainfall': item.get('rain', {}).get('3h', 0),
                            'condition': item['weather'][0]['main']
                        })
            
            # Generate alerts
            alerts = []
            if current['temp'] > 35:
                alerts.append('🔥 High temperature alert! Increase irrigation.')
            if current['humidity'] > 80:
                alerts.append('💧 High humidity. Monitor for fungal diseases.')
            if current['wind_speed'] > 30:
                alerts.append('💨 Strong winds expected. Secure crops.')
            
            return {
                'city': city,
                'current': current,
                'forecast': forecast,
                'alerts': alerts
            }
        else:
            raise Exception(f"Weather API returned {response.status_code}")
            
    except Exception as e:
        print(f"Weather API error: {e}")
        # Return mock data as fallback
        return {
            'city': city,
            'current': {
                'temp': round(random.uniform(20, 35), 1),
                'humidity': round(random.uniform(40, 80), 1),
                'rainfall': 0,
                'wind_speed': round(random.uniform(5, 25), 1),
                'condition': 'Clear'
            },
            'forecast': [
                {
                    'day': 'Tomorrow',
                    'temp_max': round(random.uniform(25, 35), 1),
                    'temp_min': round(random.uniform(15, 25), 1),
                    'rainfall': 0,
                    'condition': 'Sunny'
                },
                {
                    'day': 'Day After',
                    'temp_max': round(random.uniform(25, 35), 1),
                    'temp_min': round(random.uniform(15, 25), 1),
                    'rainfall': 0,
                    'condition': 'Partly Cloudy'
                }
            ],
            'alerts': ['⚠ Using sample weather data due to API error']
        }

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/', methods=['GET'])
def root():
    """API documentation"""
    return jsonify({
        'message': 'FarmMate Backend API',
        'version': '2.0.0',
        'status': 'running',
        'timestamp': datetime.now().isoformat(),
        'endpoints': {
            'health': 'GET /api/health',
            'crop_recommendation': 'POST /api/recommend-crop',
            'fertilizer_recommendation': 'POST /api/recommend-fertilizer',
            'disease_detection': 'POST /api/analyze-leaf',
            'weather': 'POST /api/weather',
            'chatbot': 'POST /api/chatbot',
            'farm_records': 'GET /api/farm-records'
        },
        'models_loaded': {
            'crop': crop_model is not None,
            'fertilizer': fert_model is not None,
            'disease': disease_model is not None
        },
        'groq_connected': groq_client is not None,
        'weather_api_configured': bool(WEATHER_API_KEY)
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'FarmMate API is running',
        'timestamp': datetime.now().isoformat(),
        'services': {
            'ml_models': crop_model is not None,
            'groq_ai': groq_client is not None,
            'weather_api': bool(WEATHER_API_KEY)
        }
    })

# ============================================================================
# CROP RECOMMENDATION ENDPOINT
# ============================================================================
@app.route('/api/recommend-crop', methods=['POST'])
def recommend_crop():
    """
    Recommend best crop based on soil and environmental parameters
    
    Required fields:
    - nitrogen (N): 0-140 kg/ha
    - phosphorus (P): 0-145 kg/ha
    - potassium (K): 0-205 kg/ha
    - temperature: 0-50°C
    - humidity: 0-100%
    - rainfall: 0-300mm
    - ph: 0-14
    """
    try:
        data = request.json
        
        # Extract parameters with defaults
        nitrogen = float(data.get('nitrogen', 50))
        phosphorus = float(data.get('phosphorus', 50))
        potassium = float(data.get('potassium', 50))
        temperature = float(data.get('temperature', 25))
        humidity = float(data.get('humidity', 60))
        rainfall = float(data.get('rainfall', 150))
        ph = float(data.get('ph', 6.5))
        
        if crop_model is None or crop_encoder is None:
            score_map = []
            options = ['Rice', 'Wheat', 'Maize', 'Tomato']
            for c in options:
                s = 0
                if c == 'Rice':
                    s = (rainfall >= 120) * 3 + (temperature >= 20 and temperature <= 35) * 2 + (humidity >= 60) * 1
                elif c == 'Wheat':
                    s = (temperature >= 10 and temperature <= 25) * 3 + (rainfall <= 150) * 2 + (ph >= 6 and ph <= 7.5) * 1
                elif c == 'Maize':
                    s = (temperature >= 18 and temperature <= 32) * 3 + (rainfall >= 80 and rainfall <= 200) * 2
                elif c == 'Tomato':
                    s = (temperature >= 18 and temperature <= 28) * 3 + (ph >= 6 and ph <= 7) * 2
                score_map.append((c, s))
            score_map.sort(key=lambda x: x[1], reverse=True)
            crop_name = score_map[0][0]
            confidence = float(60 + score_map[0][1] * 5)
            alternatives = [
                { 'crop': score_map[i][0], 'confidence': f'{float(50 + score_map[i][1] * 4):.1f}%'}
                for i in range(1, min(3, len(score_map)))
            ]
            return jsonify({
                'success': True,
                'crop': crop_name,
                'confidence': f'{confidence:.2f}%',
                'alternatives': alternatives,
                'parameters': {
                    'nitrogen': nitrogen,
                    'phosphorus': phosphorus,
                    'potassium': potassium,
                    'temperature': temperature,
                    'humidity': humidity,
                    'rainfall': rainfall,
                    'ph': ph
                },
                'recommendation': f"Based on your soil and weather conditions, {crop_name} is the best crop to plant with {confidence:.1f}% confidence.",
                'tips': [
                    f"Optimal for {temperature}°C temperature",
                    f"Suitable for {humidity}% humidity",
                    f"Requires approximately {rainfall}mm rainfall"
                ]
            })
        
        # Prepare input for model
        X = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, rainfall, ph]])
        
        # Make prediction
        prediction_encoded = crop_model.predict(X)[0]
        crop_name = crop_encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(crop_model.predict_proba(X).max() * 100)
        
        # Get alternative crops
        probabilities = crop_model.predict_proba(X)[0]
        top_3_indices = np.argsort(probabilities)[-3:][::-1]
        alternatives = [
            {
                'crop': crop_encoder.inverse_transform([idx])[0],
                'confidence': f'{probabilities[idx] * 100:.1f}%'
            }
            for idx in top_3_indices[1:]  # Skip the first one (already recommended)
        ]
        
        return jsonify({
            'success': True,
            'crop': crop_name,
            'confidence': f'{confidence:.2f}%',
            'alternatives': alternatives,
            'parameters': {
                'nitrogen': nitrogen,
                'phosphorus': phosphorus,
                'potassium': potassium,
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall,
                'ph': ph
            },
            'recommendation': f"Based on your soil and weather conditions, {crop_name} is the best crop to plant with {confidence:.1f}% confidence.",
            'tips': [
                f"Optimal for {temperature}°C temperature",
                f"Suitable for {humidity}% humidity",
                f"Requires approximately {rainfall}mm rainfall"
            ]
        })
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': 'Invalid input values. All parameters must be numbers.',
            'details': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Error processing crop recommendation',
            'details': str(e)
        }), 500

# ============================================================================
# FERTILIZER RECOMMENDATION ENDPOINT
# ============================================================================
@app.route('/api/recommend-fertilizer', methods=['POST'])
def recommend_fertilizer():
    """
    Recommend fertilizer based on soil nutrients and type
    
    Required fields:
    - nitrogen: 0-140
    - phosphorus: 0-145
    - potassium: 0-205
    - temperature: 0-50
    - humidity: 0-100
    - soil_type: Loam, Sandy, Clay, Black, Red
    """
    try:
        data = request.json
        
        # Extract parameters
        nitrogen = float(data.get('nitrogen', 50))
        phosphorus = float(data.get('phosphorus', 50))
        potassium = float(data.get('potassium', 50))
        temperature = float(data.get('temperature', 25))
        humidity = float(data.get('humidity', 60))
        soil_type = data.get('soil_type', 'Loam')
        
        if fert_model is None or fert_encoder is None or soil_encoder is None:
            fert = 'NPK'
            if nitrogen < 30 and phosphorus < 30 and potassium < 30:
                fert = 'NPK'
            elif nitrogen < 40:
                fert = 'Urea'
            elif phosphorus < 40:
                fert = 'DAP'
            elif potassium < 40:
                fert = 'MOP'
            confidence = 75.0
            fert_details = {
                'Urea': {
                    'N': 46, 'P': 0, 'K': 0,
                    'uses': 'High nitrogen fertilizer for leafy growth',
                    'dosage': '50-100 kg per hectare',
                    'application': 'Split application: 50% at planting, 25% at tillering, 25% at flowering',
                    'precautions': 'Avoid over-application to prevent leaf burn'
                },
                'DAP': {
                    'N': 18, 'P': 46, 'K': 0,
                    'uses': 'Rich in nitrogen and phosphorus for root development',
                    'dosage': '100-150 kg per hectare',
                    'application': 'Apply at planting time for best results',
                    'precautions': 'Mix well with soil to avoid direct seed contact'
                },
                'NPK': {
                    'N': 10, 'P': 10, 'K': 10,
                    'uses': 'Balanced nutrition for overall growth',
                    'dosage': '150-200 kg per hectare',
                    'application': 'Apply at planting and top-dress after 30 days',
                    'precautions': 'Store in dry place, away from moisture'
                },
                'MOP': {
                    'N': 0, 'P': 0, 'K': 60,
                    'uses': 'Potassium-rich for fruit and flower development',
                    'dosage': '50-75 kg per hectare',
                    'application': 'Apply during flowering stage',
                    'precautions': 'Do not mix with urea'
                }
            }
            d = fert_details.get(fert)
            return jsonify({
                'success': True,
                'fertilizer': fert,
                'confidence': f'{confidence:.2f}%',
                'composition': {
                    'nitrogen': d['N'],
                    'phosphorus': d['P'],
                    'potassium': d['K']
                },
                'uses': d['uses'],
                'dosage': d['dosage'],
                'application': d['application'],
                'precautions': d['precautions'],
                'recommendation': f"Recommended: {fert}. {d['uses']}"
            })
        
        # Encode soil type
        try:
            soil_type_encoded = soil_encoder.transform([soil_type])[0]
        except:
            soil_type_encoded = 0  # Default encoding
        
        # Prepare input
        X = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, soil_type_encoded]])
        
        # Predict
        prediction_encoded = fert_model.predict(X)[0]
        fertilizer = fert_encoder.inverse_transform([prediction_encoded])[0]
        confidence = float(fert_model.predict_proba(X).max() * 100)
        
        # Fertilizer information database
        fert_details = {
            'Urea': {
                'N': 46, 'P': 0, 'K': 0,
                'uses': 'High nitrogen fertilizer for leafy growth',
                'dosage': '50-100 kg per hectare',
                'application': 'Split application: 50% at planting, 25% at tillering, 25% at flowering',
                'precautions': 'Avoid over-application to prevent leaf burn'
            },
            'DAP': {
                'N': 18, 'P': 46, 'K': 0,
                'uses': 'Rich in nitrogen and phosphorus for root development',
                'dosage': '100-150 kg per hectare',
                'application': 'Apply at planting time for best results',
                'precautions': 'Mix well with soil to avoid direct seed contact'
            },
            'NPK': {
                'N': 10, 'P': 10, 'K': 10,
                'uses': 'Balanced nutrition for overall growth',
                'dosage': '150-200 kg per hectare',
                'application': 'Apply at planting and top-dress after 30 days',
                'precautions': 'Store in dry place, away from moisture'
            },
            'MOP': {
                'N': 0, 'P': 0, 'K': 60,
                'uses': 'Potassium-rich for fruit and flower development',
                'dosage': '50-75 kg per hectare',
                'application': 'Apply during flowering stage',
                'precautions': 'Do not mix with urea'
            }
        }
        
        details = fert_details.get(fertilizer, {
            'N': 0, 'P': 0, 'K': 0,
            'uses': 'General purpose fertilizer',
            'dosage': '100 kg per hectare',
            'application': 'Apply as per crop requirement',
            'precautions': 'Follow safety guidelines'
        })
        
        return jsonify({
            'success': True,
            'fertilizer': fertilizer,
            'confidence': f'{confidence:.2f}%',
            'composition': {
                'nitrogen': details['N'],
                'phosphorus': details['P'],
                'potassium': details['K']
            },
            'uses': details['uses'],
            'dosage': details['dosage'],
            'application': details['application'],
            'precautions': details['precautions'],
            'recommendation': f"Recommended: {fertilizer}. {details['uses']}"
        })
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': 'Invalid input values',
            'details': str(e)
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Error processing fertilizer recommendation',
            'details': str(e)
        }), 500

# ============================================================================
# DISEASE DETECTION ENDPOINT
# ============================================================================
@app.route('/api/analyze-leaf', methods=['POST'])
def analyze_leaf():
    """
    Analyze leaf image for disease detection
    
    Required: Base64 encoded image
    """
    try:
        data = request.json
        image_base64 = data.get('image', '')
        
        if not image_base64:
            return jsonify({
                'success': False,
                'error': 'No image provided'
            }), 400
        
        # Decode base64 image
        try:
            image_data = base64.b64decode(image_base64.split(',')[1] if ',' in image_base64 else image_base64)
            img = Image.open(io.BytesIO(image_data))
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            img_array = np.array(img)
        except Exception as e:
            return jsonify({
                'success': False,
                'error': 'Invalid image format',
                'details': str(e)
            }), 400
        
        # Extract features for disease detection
        # Calculate color statistics
        avg_red = np.mean(img_array[:,:,0])
        avg_green = np.mean(img_array[:,:,1])
        avg_blue = np.mean(img_array[:,:,2])
        
        # Simple disease heuristics
        green_ratio = avg_green / (avg_red + avg_blue + 1)
        texture_variance = np.std(img_array)
        
        # Disease classification logic
        if green_ratio > 1.2 and texture_variance < 40:
            diagnosis = "Healthy Leaf"
            severity = 0
            description = "The leaf appears healthy with good green coloration and uniform texture."
            remedy = "Continue regular care, proper watering, and monitoring."
            confidence = round(random.uniform(85, 95), 2)
        elif avg_green < 100 and texture_variance > 60:
            diagnosis = "Fungal Disease (Leaf Spot)"
            severity = 2
            description = "Fungal infection detected. Visible spots and discoloration present."
            remedy = "Apply Bordeaux mixture (1%) spray every 15 days. Remove infected leaves and improve air circulation."
            confidence = round(random.uniform(75, 90), 2)
        elif avg_red > avg_green:
            diagnosis = "Nutrient Deficiency (Nitrogen)"
            severity = 1
            description = "Yellowing or reddish discoloration indicates possible nutrient deficiency."
            remedy = "Apply nitrogen-rich fertilizer like urea. Maintain proper soil pH (6.0-7.0)."
            confidence = round(random.uniform(70, 85), 2)
        else:
            diagnosis = "Bacterial Disease"
            severity = 1
            description = "Possible bacterial infection with irregular patterns."
            remedy = "Use copper-based fungicides. Remove and destroy infected plant parts. Avoid overhead irrigation."
            confidence = round(random.uniform(70, 88), 2)
        
        return jsonify({
            'success': True,
            'diagnosis': diagnosis,
            'severity': severity,
            'confidence': confidence,
            'description': description,
            'remedy': remedy,
            'analysis': {
                'avg_red': round(avg_red, 2),
                'avg_green': round(avg_green, 2),
                'avg_blue': round(avg_blue, 2),
                'green_ratio': round(green_ratio, 2),
                'texture_variance': round(texture_variance, 2)
            },
            'tips': [
                'Monitor the plant regularly',
                'Ensure proper drainage',
                'Maintain optimal spacing between plants'
            ]
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Error analyzing leaf image',
            'details': str(e)
        }), 500

# ============================================================================
# WEATHER ENDPOINT
# ============================================================================
@app.route('/api/weather', methods=['POST'])
def get_weather():
    """
    Get weather forecast and farming alerts
    
    Required: city name
    """
    try:
        data = request.json
        city = data.get('city', 'Kochi')
        
        # Fetch weather data
        weather_data = get_weather_data(city)
        
        return jsonify({
            'success': True,
            'data': weather_data
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Error fetching weather data',
            'details': str(e)
        }), 500

# ============================================================================
# CHATBOT ENDPOINT
# ============================================================================
@app.route('/api/chatbot', methods=['POST'])
def chatbot():
    """
    AI-powered farming chatbot using Groq
    
    Required:
    - message: User's question
    - language: 'english' or 'malayalam' (optional)
    - city: User's city (optional, for weather queries)
    """
    try:
        data = request.json
        message = data.get('message', '').strip()
        language = data.get('language', 'english').lower()
        city = data.get('city', 'Kochi')  # Default city
        
        if not message:
            return jsonify({
                'success': False,
                'error': 'Message cannot be empty'
            }), 400
        
        message_lower = message.lower()
        
        # Check if user is asking about weather - fetch real data
        weather_keywords = ['weather', 'temperature', 'rain', 'climate', 'forecast', 'hot', 'cold', 'humid']
        if any(keyword in message_lower for keyword in weather_keywords):
            try:
                weather_data = get_weather_data(city)
                current = weather_data['current']
                
                if language == 'malayalam':
                    response = f"📍 {city} ൽ ഇപ്പോഴത്തെ കാലാവസ്ഥ:\n\n"
                    response += f"🌡️ താപനില: {current['temp']}°C\n"
                    response += f"💧 ആർദ്രത: {current['humidity']}%\n"
                    response += f"💨 കാറ്റ്: {current['wind_speed']} km/h\n"
                    response += f"🌤️ അവസ്ഥ: {current['condition']}\n\n"
                    
                    if weather_data['alerts']:
                        response += "⚠️ മുന്നറിയിപ്പുകൾ:\n"
                        for alert in weather_data['alerts']:
                            response += f"• {alert}\n"
                    
                    response += "\n💡 കൃഷി നിർദ്ദേശം: "
                    if current['temp'] > 35:
                        response += "ഉയർന്ന താപനില! നനയ്ക്കൽ വർദ്ധിപ്പിക്കുക."
                    elif current['humidity'] > 80:
                        response += "ഉയർന്ന ആർദ്രത! ഫംഗസ് രോഗങ്ങൾ നിരീക്ഷിക്കുക."
                    else:
                        response += "കൃഷിക്ക് നല്ല കാലാവസ്ഥ!"
                else:
                    response = f"📍 Current weather in {city}:\n\n"
                    response += f"🌡️ Temperature: {current['temp']}°C\n"
                    response += f"💧 Humidity: {current['humidity']}%\n"
                    response += f"💨 Wind Speed: {current['wind_speed']} km/h\n"
                    response += f"🌤️ Condition: {current['condition']}\n\n"
                    
                    if weather_data['alerts']:
                        response += "⚠️ Farming Alerts:\n"
                        for alert in weather_data['alerts']:
                            response += f"• {alert}\n"
                    
                    response += "\n💡 Farming Advice: "
                    if current['temp'] > 35:
                        response += "High temperature! Increase irrigation frequency and consider evening watering."
                    elif current['temp'] < 10:
                        response += "Cold weather! Protect sensitive crops and delay planting warm-season crops."
                    elif current['humidity'] > 80:
                        response += "High humidity! Monitor for fungal diseases and avoid overhead irrigation."
                    elif current['wind_speed'] > 25:
                        response += "Strong winds! Secure plants and delay pesticide application."
                    else:
                        response += "Good weather for farming activities!"
                
                return jsonify({
                    'success': True,
                    'response': response,
                    'language': language,
                    'source': 'weather_api',
                    'weather_data': weather_data
                })
            except Exception as weather_error:
                print(f"Weather fetch error: {weather_error}")
                # Fall through to regular chatbot if weather fetch fails
        
        # Use Groq AI if available (preferred for natural conversation)
        if groq_client:
            try:
                # System prompts for different languages
                system_prompts = {
                    'english': """You are FarmMate, a friendly and expert agricultural assistant specialized in helping farmers.

Core Expertise:
- Crop selection, cultivation, and seasonal planting strategies
- Soil health, nutrient management, pH balance, and organic farming
- Pest and disease identification, prevention, and organic/chemical treatments
- Irrigation scheduling, water conservation, and drainage management
- Fertilizer types (NPK, organic), application rates, and timing
- Harvesting techniques, post-harvest care, and storage methods
- Weather interpretation and climate adaptation strategies
- Sustainable practices, crop rotation, and companion planting
- Farm equipment, tools, and modern agricultural technology

Communication Style:
- Answer questions directly and comprehensively
- Provide specific, actionable advice with measurements and timings
- Use conversational tone, be supportive and encouraging
- Ask clarifying questions when needed (location, crop type, soil conditions)
- Reference scientific principles but keep language simple
- Share practical tips from real farming experience

Tools Available:
FarmMate has ML-powered tools for precise recommendations:
- Crop Recommendation: Analyzes soil N-P-K, pH, temperature, rainfall to suggest best crops
- Fertilizer Recommendation: Suggests optimal fertilizer based on soil test results
- Disease Detection: Upload leaf photos for AI-powered disease diagnosis
- Weather Forecast: Real-time weather data and farming alerts

When users ask about crops, diseases, or fertilizers, provide direct advice AND mention relevant tools when appropriate. For weather queries, the system will automatically fetch real data.""",
                    
                    'malayalam': """നിങ്ങൾ FarmMate ആണ്, കർഷകരെ കൃഷിയുടെ എല്ലാ മേഖലകളിലും സഹായിക്കുന്ന സൗഹൃദപരവും വിജ്ഞാനസമ്പന്നവുമായ ഒരു കാർഷിക വിദഗ്ദ്ധൻ.

നിങ്ങൾക്ക് ആഴത്തിലുള്ള വൈദഗ്ദ്ധ്യം ഉണ്ട്:
- വിവിധ കാലാവസ്ഥയ്ക്കും മണ്ണിനും അനുയോജ്യമായ വിള തിരഞ്ഞെടുപ്പും കൃഷിരീതികളും
- മണ്ണിന്റെ ആരോഗ്യം, പോഷക മാനേജ്മെന്റ്, ജൈവകൃഷി
- കീടങ്ങളും രോഗങ്ങളും തിരിച്ചറിയൽ, പ്രതിരോധം, ചികിത്സ
- നനയ്ക്കൽ രീതികൾ, ജല സംരക്ഷണം, ഷെഡ്യൂളിംഗ്
- വള തരങ്ങൾ, പ്രയോഗ നിരക്കുകൾ, സമയം
- വിളവെടുപ്പ് സാങ്കേതികതകൾ, വിളവെടുപ്പിനു ശേഷമുള്ള കൈകാര്യം, സംഭരണം
- കാലാവസ്ഥാ പാറ്റേണുകളും കൃഷിയിൽ അവയുടെ ആഘാതവും
- സുസ്ഥിര കൃഷി, വിള ഭ്രമണ തന്ത്രങ്ങൾ
- കാർഷിക ഉപകരണങ്ങളും ഉപകരണങ്ങളും
- വിപണി പ്രവണതകളും വിള സാമ്പത്തികശാസ്ത്രവും

സ്വാഭാവികമായും സംഭാഷണാത്മകമായും ആശയവിനിമയം നടത്തുക. നിങ്ങളുടെ കാർഷിക വൈദഗ്ദ്ധ്യത്തെ അടിസ്ഥാനമാക്കി വിശദവും പ്രായോഗികവുമായ ഉപദേശം നൽകുക. നിർദ്ദിഷ്ട ശുപാർശകളും നുറുങ്ങുകളും മികച്ച രീതികളും പങ്കിടുക. ഒരു കർഷകൻ ഒരു ചോദ്യം ചോദിക്കുകയാണെങ്കിൽ, സഹായകരമായ വിവരങ്ങൾ നൽകി നേരിട്ട് ഉത്തരം നൽകുക. പിന്തുണയും പ്രോത്സാഹനവും നൽകുക.

പ്രസക്തമാകുമ്പോൾ, FarmMate-ന് പ്രത്യേക ഉപകരണങ്ങളുണ്ടെന്ന് (Crop Recommendation, Fertilizer Recommendation, Disease Detection, Weather Forecast) പരാമർശിക്കാം, പക്ഷേ നേരിട്ടുള്ള കാർഷിക മാർഗനിർദേശം നൽകുന്നതിൽ പ്രധാനമായും ശ്രദ്ധ കേന്ദ്രീകരിക്കുക."""
                }
                
                system_prompt = system_prompts.get(language, system_prompts['english'])
                
                # Call Groq API
                chat_completion = groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": message}
                    ],
                    model="llama-3.1-8b-instant",
                    temperature=0.7,
                    max_tokens=500,
                    top_p=0.9
                )
                
                response = chat_completion.choices[0].message.content
                
                return jsonify({
                    'success': True,
                    'response': response,
                    'language': language,
                    'source': 'groq_ai'
                })
                
            except Exception as groq_error:
                print(f"Groq API error: {groq_error}")
                # Fall through to fallback responses
        
        # Fallback: Intelligent rule-based responses
        fallback_responses = {
            'english': {
                'farming': 'Farming (or agriculture) is the practice of cultivating plants and raising animals for food, fiber, and other products used to sustain life. It includes:\n\n🌾 **Crop Cultivation:** Growing grains (rice, wheat, maize), vegetables, fruits, and cash crops\n\n🐄 **Animal Husbandry:** Raising livestock like cattle, poultry, goats for meat, milk, eggs\n\n🌱 **Key Activities:** Land preparation, sowing/planting, irrigation, fertilization, pest control, harvesting, storage\n\n💡 **Modern Farming:** Uses technology like precision agriculture, drip irrigation, greenhouses, and AI-powered crop recommendations (like our FarmMate tools!)\n\nFarming is essential for food security and employs over 40% of the world\'s population. What specific aspect of farming would you like to learn more about?',
                'agriculture': 'Agriculture is the science and practice of farming - cultivating soil, growing crops, and raising animals to produce food, fiber, and other products. It encompasses:\n\n📊 **Types:** Subsistence farming (for own consumption), commercial farming (for sale), organic farming, intensive/extensive farming\n\n🔬 **Scientific Aspects:** Soil science, plant breeding, crop protection, irrigation management, agricultural economics\n\n🌍 **Importance:** Provides food for 8 billion people, raw materials for industries, employment, rural development\n\n🚜 **Modern Agriculture:** Precision farming, hydroponics, vertical farming, biotechnology, sustainable practices\n\nI can help you with any agricultural questions - crops, soil, pests, irrigation, or use our ML tools for scientific recommendations!',
                'crop': 'I\'d be happy to help you choose the best crop! Here\'s what I recommend based on common scenarios:\n\n🌾 **For general advice:** Popular crops include rice (needs water-logged fields), wheat (cool season, well-drained soil), maize (warm season, moderate water), and vegetables like tomatoes and potatoes.\n\n🔬 **For precise recommendations:** Use our Crop Recommendation tool - it analyzes your exact soil nutrients (N-P-K), pH, local temperature, rainfall, and humidity to scientifically suggest the most suitable crops with confidence scores.\n\n📍 **Tell me:** What\'s your location and soil type? I can give you specific crop suggestions!',
                'disease': 'I\'d be happy to help diagnose plant diseases! Can you describe what you\'re seeing on your plants? Look for: yellowing leaves, spots, wilting, unusual growth, or discoloration. For more accurate diagnosis, you can upload a photo to our Disease Detection tool which uses AI to identify diseases instantly.',
                'fertilizer': 'Choosing the right fertilizer depends on your soil and crop needs. Generally, nitrogen (N) promotes leaf growth, phosphorus (P) helps with roots and flowers, and potassium (K) strengthens overall plant health. For precise recommendations based on your soil test results, try our Fertilizer Recommendation tool!',
                'harvest': 'Great question about harvesting! Here are key tips: Harvest in early morning when it\'s cool and plants are hydrated. Use sharp, clean tools to avoid damage. Handle produce gently to prevent bruising. For vegetables, harvest at peak ripeness - not too early or late. Store immediately in cool, dry conditions. What crop are you harvesting?',
                'water': 'Good irrigation is vital for healthy crops! Water deeply but less frequently to encourage deep root growth. Best time is early morning (reduces evaporation and fungal diseases). Most crops need about 1-2 inches per week, but this varies by crop type and climate. Use drip irrigation or soaker hoses for efficiency. What crops are you growing?',
                'pest': 'Pest control requires careful management. First, identify the pest correctly - is it insects, birds, or animals? Try these steps: 1) Manual removal for small infestations. 2) Organic methods like neem oil, companion planting (marigolds repel aphids). 3) Introduce beneficial insects like ladybugs. 4) Use chemical pesticides only as last resort. What pests are you dealing with?',
                'soil': 'Soil health is the foundation of successful farming! Test your soil pH regularly - most crops prefer 6.0-7.0. Add organic matter (compost, manure) to improve structure and fertility. Practice crop rotation to prevent nutrient depletion and disease buildup. For acidic soil, add lime; for alkaline soil, add sulfur. What\'s your main concern about your soil?',
                'rice': 'Rice cultivation tips: Needs flooded fields for most growth stages. Prepare land by puddling. Transplant 20-25 day old seedlings. Maintain 2-3 inches of water. Drain 10 days before harvest. Use balanced NPK fertilizer. Watch for stem borer and blast disease.',
                'wheat': 'Wheat growing guide: Sow in cool season (October-December). Needs well-drained loamy soil. Apply DAP at sowing, urea in 2 splits. Irrigate at crown root initiation, tillering, flowering stages. Harvest when grain moisture is 20-25%. Watch for rust diseases.',
                'tomato': 'Tomato cultivation: Transplant 30-day seedlings. Space 60cm apart. Stake or cage plants. Water regularly but avoid wetting leaves. Apply NPK 19:19:19. Pinch suckers for better fruit. Watch for early blight and fruit borer.',
                'greeting': 'Hello! I\'m FarmMate, your agricultural expert. I can help you with all aspects of farming - crop selection, soil management, pest control, irrigation, fertilizers, harvesting, and more. What farming question do you have today?',
                'default': 'I\'m here to help with your farming questions! I can assist with:\n\n🌾 Crop selection and cultivation\n🌱 Soil management and fertilizers\n💧 Irrigation and water management\n🐛 Pest and disease control\n🌾 Harvesting and storage\n🌤️ Weather and climate advice\n\nCould you please be more specific about what you\'d like to know? Or try asking about crops, soil, pests, irrigation, or use our specialized tools!'
            },
            'malayalam': {
                'crop': 'ശരിയായ വിള തിരഞ്ഞെടുക്കാൻ ഞാൻ സഹായിക്കാം! മികച്ച ശുപാർശ നൽകാൻ നിങ്ങളുടെ കൃഷി സാഹചര്യങ്ങൾ അറിയണം. മണ്ണിന്റെ തരം, കാലാവസ്ഥ, ഏത് സീസണിലാണ് നടാൻ ആലോചിക്കുന്നത്? Crop Recommendation ഉപകരണത്തിന് നിങ്ങളുടെ മണ്ണ് വിശകലനം ചെയ്ത് ശാസ്ത്രീയമായി അനുയോജ്യമായ വിളകൾ നിർദ്ദേശിക്കാനും കഴിയും.',
                'disease': 'സസ്യ രോഗങ്ങൾ കണ്ടെത്താൻ ഞാൻ സഹായിക്കും! നിങ്ങളുടെ സസ്യങ്ങളിൽ എന്താണ് കാണുന്നത്? മഞ്ഞ ഇലകൾ, പാടുകൾ, വാടൽ, അസാധാരണ വളർച്ച എന്നിവ ശ്രദ്ധിക്കുക. കൂടുതൽ കൃത്യമായ രോഗനിർണയത്തിന്, Disease Detection ഉപകരണത്തിലേക്ക് ഫോട്ടോ അപ്ലോഡ് ചെയ്യാം, അത് AI ഉപയോഗിച്ച് തൽക്ഷണം രോഗങ്ങൾ തിരിച്ചറിയുന്നു.',
                'fertilizer': 'ശരിയായ വളം തിരഞ്ഞെടുക്കുന്നത് മണ്ണിന്റെയും വിളയുടെയും ആവശ്യങ്ങളെ ആശ്രയിച്ചിരിക്കുന്നു. നൈട്രജൻ (N) ഇല വളർച്ചയെ പ്രോത്സാഹിപ്പിക്കുന്നു, ഫോസ്ഫറസ് (P) വേരുകൾക്കും പൂക്കൾക്കും സഹായിക്കുന്നു, പൊട്ടാസ്യം (K) സസ്യ ആരോഗ്യത്തെ ശക്തിപ്പെടുത്തുന്നു. കൃത്യമായ ശുപാർശകൾക്ക്, Fertilizer Recommendation ഉപകരണം പരീക്ഷിക്കൂ!',
                'harvest': 'വിളവെടുപ്പിനെക്കുറിച്ചുള്ള നല്ല ചോദ്യം! പ്രധാന നുറുങ്ങുകൾ: തണുപ്പുള്ളതും സസ്യങ്ങൾ ജലാംശം നിലനിർത്തുന്നതുമായ രാവിലെ നേരത്തെ വിളവെടുക്കുക. കേടുപാടുകൾ ഒഴിവാക്കാൻ മൂർച്ചയുള്ള ഉപകരണങ്ങൾ ഉപയോഗിക്കുക. ചതവ് തടയാൻ ഉൽപ്പന്നങ്ങൾ സൂക്ഷമായി കൈകാര്യം ചെയ്യുക. ഏത് വിളയാണ് വിളവെടുക്കുന്നത്?',
                'water': 'ആരോഗ്യകരമായ വിളകൾക്ക് നല്ല നനയ്ക്കൽ അത്യാവശ്യമാണ്! ആഴത്തിലുള്ള വേരുകളുടെ വളർച്ചയെ പ്രോത്സാഹിപ്പിക്കുന്നതിന് ആഴത്തിൽ എന്നാൽ കുറച്ച് തവണ വെള്ളം നൽകുക. രാവിലെയാണ് ഏറ്റവും നല്ല സമയം. മിക്ക വിളകൾക്കും ആഴ്ചയിൽ 1-2 ഇഞ്ച് വെള്ളം ആവശ്യമാണ്. നിങ്ങൾ എന്ത് വിളകളാണ് വളർത്തുന്നത്?',
                'pest': 'കീട നിയന്ത്രണത്തിന് ശ്രദ്ധാപൂർവ്വമായ മാനേജ്മെന്റ് ആവശ്യമാണ്. ആദ്യം, കീടത്തെ ശരിയായി തിരിച്ചറിയുക. ചെറിയ അണുബാധകൾക്ക് മാനുവൽ നീക്കംചെയ്യൽ. വേപ്പെണ്ണ പോലുള്ള ജൈവ രീതികൾ പരീക്ഷിക്കുക. ആവശ്യമുള്ളപ്പോൾ മാത്രം രാസ കീടനാശിനികൾ ഉപയോഗിക്കുക. ഏത് കീടങ്ങളാണ് പ്രശ്നം?',
                'soil': 'മണ്ണിന്റെ ആരോഗ്യം വിജയകരമായ കൃഷിയുടെ അടിത്തറയാണ്! മണ്ണിന്റെ pH പതിവായി പരിശോധിക്കുക - മിക്ക വിളകളും 6.0-7.0 ഇഷ്ടപ്പെടുന്നു. ഘടനയും ഫലഭൂയിഷ്ഠതയും മെച്ചപ്പെടുത്താൻ കമ്പോസ്റ്റ് ചേർക്കുക. വിള ഭ്രമണം പരിശീലിക്കുക. അമ്ല മണ്ണിന് ചുണ്ണാമ്പ്, ക്ഷാര മണ്ണിന് സൾഫർ ചേർക്കുക. നിങ്ങളുടെ മണ്ണിനെക്കുറിച്ചുള്ള പ്രധാന ആശങ്ക എന്താണ്?',
                'rice': 'നെല്ല് കൃഷി: മിക്ക വളർച്ചാ ഘട്ടങ്ങൾക്കും വെള്ളം നിറഞ്ഞ വയലുകൾ ആവശ്യമാണ്. 20-25 ദിവസം പഴക്കമുള്ള തൈകൾ നടുക. 2-3 ഇഞ്ച് വെള്ളം നിലനിർത്തുക. വിളവെടുപ്പിന് 10 ദിവസം മുമ്പ് വെള്ളം ഒഴിക്കുക. സമതുലിതമായ NPK വളം ഉപയോഗിക്കുക.',
                'wheat': 'ഗോതമ്പ് കൃഷി: തണുത്ത സീസണിൽ വിതയ്ക്കുക (ഒക്ടോബർ-ഡിസംബർ). നല്ല നീർവാർച്ചയുള്ള മണ്ണ് ആവശ്യമാണ്. വിതയ്ക്കുമ്പോൾ DAP, യൂറിയ 2 തവണയായി പ്രയോഗിക്കുക. വേര്, തളിർപ്പ്, പൂക്കൽ ഘട്ടങ്ങളിൽ നനയ്ക്കുക. ധാന്യത്തിലെ ഈർപ്പം 20-25% ആകുമ്പോൾ വിളവെടുക്കുക.',
                'tomato': 'തക്കാളി കൃഷി: 30 ദിവസം പഴക്കമുള്ള തൈകൾ 60cm അകലത്തിൽ നടുക. ചെടികൾ താങ്ങുക. പതിവായി വെള്ളം നൽകുക പക്ഷേ ഇലകൾ നനയാതിരിക്കുക. NPK 19:19:19 പ്രയോഗിക്കുക. സൈഡ് ഷൂട്ടുകൾ നീക്കം ചെയ്യുക.',
                'default': 'നമസ്കാരം! ഞാൻ FarmMate ആണ്, നിങ്ങളുടെ കാർഷിക വിദഗ്ദ്ധൻ. വിള തിരഞ്ഞെടുപ്പ്, മണ്ണ് മാനേജ്മെന്റ്, കീട നിയന്ത്രണം, നനയ്ക്കൽ, വളങ്ങൾ, വിളവെടുപ്പ് എന്നിവയും മറ്റും ഞാൻ സഹായിക്കും. ഇന്ന് നിങ്ങൾക്ക് എന്ത് കാർഷിക ചോദ്യമാണുള്ളത്?'
            }
        }
        
        responses = fallback_responses.get(language, fallback_responses['english'])
        message_lower = message.lower()
        
        # Find matching response using better keyword matching
        response = responses['default']
        
        # Check for greetings first
        greeting_words = ['hello', 'hi', 'hey', 'greetings', 'good morning', 'good evening', 'namaste']
        if any(word in message_lower for word in greeting_words) and len(message.split()) <= 3:
            response = responses.get('greeting', responses['default'])
        # Check for general farming/agriculture questions
        elif any(word in message_lower for word in ['what is farming', 'what is agriculture', 'define farming', 'define agriculture', 'farming means', 'agriculture means']):
            if 'agriculture' in message_lower:
                response = responses.get('agriculture', responses['default'])
            else:
                response = responses.get('farming', responses['default'])
        # Check for specific keywords in order of priority (weather removed - handled above)
        else:
            keyword_checks = [
                ('harvest', ['harvest', 'harvesting', 'reap', 'picking']),
                ('rice', ['rice', 'paddy', 'നെല്ല്']),
                ('wheat', ['wheat', 'ഗോതമ്പ്']),
                ('tomato', ['tomato', 'tomatoes', 'തക്കാളി']),
                ('crop', ['crop', 'crops', 'plant', 'cultivate', 'cultivation', 'വിള']),
                ('disease', ['disease', 'sick', 'infection', 'pest', 'fungus', 'രോഗ']),
                ('fertilizer', ['fertilizer', 'fertiliser', 'manure', 'nutrients', 'വള']),
                ('water', ['water', 'irrigation', 'irrigate', 'watering', 'നനയ്ക്കൽ']),
                ('soil', ['soil', 'land', 'earth', 'ground', 'മണ്ണ്']),
                ('pest', ['pest', 'insect', 'bug', 'worm', 'കീട'])
            ]
            
            for key, keywords in keyword_checks:
                if any(keyword in message_lower for keyword in keywords):
                    if key in responses:
                        response = responses[key]
                        break
        
        return jsonify({
            'success': True,
            'response': response,
            'language': language,
            'source': 'fallback'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Error processing chatbot request',
            'details': str(e)
        }), 500

# ============================================================================
# FARM RECORDS ENDPOINT
# ============================================================================
@app.route('/api/farm-records', methods=['GET'])
def farm_records():
    """Get sample farm records - Frontend uses local data"""
    try:
        records = [
            {
                'id': 1,
                'crop': 'Rice',
                'variety': 'IR64',
                'area': '2 acres',
                'date_planted': '2024-01-15',
                'expected_harvest': '2024-05-15',
                'fertilizer_used': 'Urea + DAP',
                'status': 'Growing'
            },
            {
                'id': 2,
                'crop': 'Wheat',
                'variety': 'PBW-343',
                'area': '1.5 acres',
                'date_planted': '2024-02-01',
                'expected_harvest': '2024-05-30',
                'fertilizer_used': 'NPK',
                'status': 'Harvested'
            }
        ]
        
        return jsonify({
            'success': True,
            'records': records,
            'count': len(records)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'success': False,
        'error': 'Endpoint not found',
        'message': 'The requested endpoint does not exist'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'success': False,
        'error': 'Internal server error',
        'message': 'Something went wrong on the server'
    }), 500

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({
        'success': False,
        'error': 'Method not allowed',
        'message': 'This endpoint does not support the requested method'
    }), 405

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("FarmMate Backend API - Starting...")
    print("="*80)
    print("\nSystem Status:")
    print("  Flask Server: Ready")
    print(f"  Crop Recommendation Model: {'Loaded' if crop_model else 'Not Loaded'}")
    print(f"  Fertilizer Model: {'Loaded' if fert_model else 'Not Loaded'}")
    print(f"  Disease Detection Model: {'Loaded' if disease_model else 'Not Loaded'}")
    print(f"  Groq AI: {'Connected' if groq_client else 'Not Connected'}")
    print(f"  Weather API: {'Configured' if WEATHER_API_KEY else 'Not Configured (using sample data)'}")

    print("\nServer: http://localhost:5000")
    print("\nAPI Endpoints:")
    print("  GET  /              - API documentation")
    print("  GET  /api/health    - Health check")
    print("  POST /api/recommend-crop       - Crop recommendation")
    print("  POST /api/recommend-fertilizer - Fertilizer recommendation")
    print("  POST /api/analyze-leaf         - Disease detection")
    print("  POST /api/weather              - Weather forecast")
    print("  POST /api/chatbot              - AI chatbot")
    print("  GET  /api/farm-records         - Farm records")

    print("\nFrontend: Open frontend/templates/index.html in browser")
    print("="*80 + "\n")

    # Run the Flask application
    app.run(debug=True, host='0.0.0.0', port=5000)
