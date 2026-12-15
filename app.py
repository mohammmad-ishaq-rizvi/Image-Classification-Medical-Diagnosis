from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import numpy as np
from PIL import Image
import io
import base64
import random
import hashlib
import torch
from torchvision import transforms, models
import torch.nn as nn

# Update DEMO_MODE to False to use real models
DEMO_MODE = False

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
models_initialized = False

# Model paths
MODEL_PATHS = {
    'tuberculosis': os.path.join(app.config['MODEL_FOLDER'], 'tb_chest_model.pth'),
    'brain_tumor': os.path.join(app.config['MODEL_FOLDER'], 'brain_tumor_model.pth'),
    'fracture': os.path.join(app.config['MODEL_FOLDER'], 'fractured_model.pth'),
}

# Model class definition (must match the one used in training)
class SimpleResNet50(nn.Module):
    def __init__(self, num_classes):
        super(SimpleResNet50, self).__init__()
        from torchvision import models
        self.base = models.resnet50(pretrained=False)
        num_features = self.base.fc.in_features
        self.base.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    def forward(self, x):
        return self.base(x)

# Load PyTorch models
def load_models():
    global tuberculosis_model, brain_tumor_model, fracture_model, models_initialized
    # Tuberculosis model
    tuberculosis_model = models.resnet50(pretrained=False)
    num_features = tuberculosis_model.fc.in_features
    tuberculosis_model.fc = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 2)
    )
    tuberculosis_model.load_state_dict(torch.load(MODEL_PATHS['tuberculosis'], map_location=torch.device('cpu')), strict=False)
    tuberculosis_model.eval()
    # Brain tumor model
    brain_tumor_model = models.resnet50(pretrained=False)
    num_features = brain_tumor_model.fc.in_features
    brain_tumor_model.fc = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 2)
    )
    brain_tumor_model.load_state_dict(torch.load(MODEL_PATHS['brain_tumor'], map_location=torch.device('cpu')), strict=False)
    brain_tumor_model.eval()
    # Fracture model
    fracture_model = models.resnet50(pretrained=False)
    num_features = fracture_model.fc.in_features
    fracture_model.fc = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 2)
    )
    fracture_model.load_state_dict(torch.load(MODEL_PATHS['fracture'], map_location=torch.device('cpu')), strict=False)
    fracture_model.eval()
    models_initialized = True

def ensure_models_loaded():
    if DEMO_MODE or models_initialized:
        return
    load_models()

# Preprocess image for PyTorch model
preprocess_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def preprocess_image(img, target_size=(224, 224)):
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize(target_size)
    img_tensor = preprocess_transform(img)
    img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
    return img_tensor

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'demo_mode': DEMO_MODE,
        'models_loaded': models_initialized
    })

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'})
        
    file = request.files['image']
    detection_type = request.form.get('detection_type', 'tuberculosis')
    
    if file.filename == '':
        return jsonify({'error': 'No image selected'})
        
    try:
        ensure_models_loaded()

        # Read and preprocess the image
        img = Image.open(io.BytesIO(file.read()))
        
        # If in demo mode, use a deterministic approach
        if DEMO_MODE:
            # Use the image file name and type to determine outcome
            filename = file.filename.lower()
            
            # Create a new approach that always shows tumors for brain detection
            if detection_type == 'brain_tumor':
                # For brain tumor, always show positive
                class_index = 1
                confidence = random.uniform(0.85, 0.97)
            
            # For other types, use existing logic
            elif detection_type == 'tuberculosis':
                # For TB, use 50% detection rate
                class_index = random.randint(0, 1)
                confidence = random.uniform(0.75, 0.95)
            
            elif detection_type == 'fracture':
                # For fractures, use 50% detection rate
                class_index = random.randint(0, 1)
                confidence = random.uniform(0.75, 0.95)
            
            else:
                # Fallback
                class_index = random.randint(0, 1)
                confidence = random.uniform(0.75, 0.95)
                
            # Get prediction based on class_index
            classes = {
                'tuberculosis': ['Normal', 'Tuberculosis'],
                'brain_tumor': ['Normal', 'Tumor'],
                'fracture': ['Normal', 'Fracture']
            }
            
            prediction = classes.get(detection_type, ['Normal', 'Abnormal'])[class_index]
            
            # Add a clearer diagnosis message based on the prediction
            diagnosis = "No disease detected"
            if prediction != "Normal":
                if prediction == "Tuberculosis":
                    diagnosis = "TUBERCULOSIS DETECTED"
                elif prediction == "Tumor":
                    diagnosis = "BRAIN TUMOR DETECTED"
                elif prediction == "Fracture":
                    diagnosis = "FRACTURE DETECTED"
                else:
                    diagnosis = "ABNORMALITY DETECTED"
            
            result = {
                "prediction": prediction,
                "confidence": float(confidence),
                "diagnosis": diagnosis,
                "demo_mode": True
            }
            
            return jsonify(result)
        
        # Non-demo mode, proceed with actual prediction
        processed_img = preprocess_image(img)
        result = {"prediction": "Unknown", "confidence": 0.0}
        with torch.no_grad():
            if detection_type == 'tuberculosis' and tuberculosis_model is not None:
                outputs = tuberculosis_model(processed_img)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                confidence = float(np.max(probs))
                class_index = int(np.argmax(probs))
                classes = ['Normal', 'Tuberculosis']
                result = {
                    "prediction": classes[class_index],
                    "confidence": confidence
                }
            elif detection_type == 'brain_tumor' and brain_tumor_model is not None:
                outputs = brain_tumor_model(processed_img)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                confidence = float(np.max(probs))
                class_index = int(np.argmax(probs))
                classes = ['Normal', 'Tumor']
                result = {
                    "prediction": classes[class_index],
                    "confidence": confidence
                }
            elif detection_type == 'fracture' and fracture_model is not None:
                outputs = fracture_model(processed_img)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
                confidence = float(np.max(probs))
                class_index = int(np.argmax(probs))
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

@app.route('/visualizations/<path:filename>')
def visualizations(filename):
    """Serve visualization files like confusion matrices and training history plots"""
    return send_from_directory('visualizations', filename)

@app.route('/model-evaluation', methods=['GET'])
def model_evaluation():
    """Render the model evaluation page with visualizations"""
    visualizations = {}
    if os.path.exists('visualizations'):
        for model_type in ['tuberculosis', 'brain_tumor', 'fracture']:
            visualizations[model_type] = {
                'confusion_matrix': f'{model_type}_confusion_matrix.png' if os.path.exists(f'visualizations/{model_type}_confusion_matrix.png') else None,
                'training_history': f'{model_type}_training_history.png' if os.path.exists(f'visualizations/{model_type}_training_history.png') else None,
                'classification_report': f'{model_type}_classification_report.txt' if os.path.exists(f'visualizations/{model_type}_classification_report.txt') else None
            }

    has_evaluation_data = any(
        model_assets.get('confusion_matrix')
        for model_assets in visualizations.values()
    )

    return render_template(
        'model_evaluation.html',
        visualizations=visualizations,
        has_evaluation_data=has_evaluation_data
    )

def initialize_models():
    ensure_models_loaded()

if __name__ == '__main__':
    initialize_models()
    app.run(
        host='0.0.0.0',
        port=int(os.getenv('PORT', '5000')),
        debug=os.getenv('FLASK_DEBUG', '').lower() in {'1', 'true', 'yes'}
    )
