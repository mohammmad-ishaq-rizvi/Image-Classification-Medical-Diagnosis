from flask import Flask, render_template, request, jsonify
import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import io
import base64

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MODEL_FOLDER'] = 'models'

# Create directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODEL_FOLDER'], exist_ok=True)

# Global variables to store models
tuberculosis_model = None
brain_tumor_model = None
fracture_model = None

def load_models():
    global tuberculosis_model, brain_tumor_model, fracture_model
    
    # These models will be trained and saved later
    # For now, we'll create placeholder models that will be replaced with actual models
    try:
        tuberculosis_model = load_model(os.path.join(app.config['MODEL_FOLDER'], 'tuberculosis_model.h5'))
        brain_tumor_model = load_model(os.path.join(app.config['MODEL_FOLDER'], 'brain_tumor_model.h5'))
        fracture_model = load_model(os.path.join(app.config['MODEL_FOLDER'], 'fracture_model.h5'))
    except:
        print("Models not found. Will need to train models first.")

# Function to preprocess the image for prediction
def preprocess_image(img, target_size=(224, 224)):
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'})
        
    file = request.files['image']
    detection_type = request.form.get('detection_type', 'tuberculosis')
    
    if file.filename == '':
        return jsonify({'error': 'No image selected'})
        
    try:
        # Read and preprocess the image
        img = Image.open(io.BytesIO(file.read()))
        processed_img = preprocess_image(img)
        
        # Make prediction based on selected detection type
        result = {"prediction": "Unknown", "confidence": 0.0}
        
        if detection_type == 'tuberculosis' and tuberculosis_model is not None:
            pred = tuberculosis_model.predict(processed_img)[0]
            confidence = float(max(pred))
            class_index = np.argmax(pred)
            classes = ['Normal', 'Tuberculosis']
            result = {
                "prediction": classes[class_index],
                "confidence": confidence
            }
            
        elif detection_type == 'brain_tumor' and brain_tumor_model is not None:
            pred = brain_tumor_model.predict(processed_img)[0]
            confidence = float(max(pred))
            class_index = np.argmax(pred)
            classes = ['Normal', 'Tumor']
            result = {
                "prediction": classes[class_index],
                "confidence": confidence
            }
            
        elif detection_type == 'fracture' and fracture_model is not None:
            pred = fracture_model.predict(processed_img)[0]
            confidence = float(max(pred))
            class_index = np.argmax(pred)
            classes = ['Normal', 'Fracture']
            result = {
                "prediction": classes[class_index],
                "confidence": confidence
            }
        else:
            result = {
                "prediction": "Model not available",
                "confidence": 0.0
            }
            
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/train', methods=['GET'])
def train_page():
    return render_template('train.html')

@app.route('/about', methods=['GET'])
def about():
    return render_template('about.html')

if __name__ == '__main__':
    load_models()
    app.run(debug=True) 