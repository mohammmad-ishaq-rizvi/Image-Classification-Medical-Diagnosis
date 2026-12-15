# Medical Image Classification System

A web application for detecting tuberculosis, brain tumors, and fractures from medical images using deep learning.

## Features

- **Tuberculosis Detection**: Analyzes chest X-rays to detect tuberculosis
- **Brain Tumor Detection**: Identifies brain tumors in MRI scans
- **Fracture Detection**: Detects bone fractures in X-ray images
- **Interactive Web Interface**: Easy-to-use UI for uploading and analyzing images
- **Model Training**: Ability to train custom models on your own datasets

## Installation

1. Clone this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create placeholder models for testing (optional):

```bash
python create_placeholder_models.py
```

## Quick Start (Without Model Training)

If you want to run the application without installing TensorFlow or training models:

1. Set up a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install only Flask and required web components:
```bash
pip install flask pillow numpy
```

3. Run the application in demo mode:
```bash
# Add this line to the app.py file at the beginning:
# DEMO_MODE = True
# And modify the load_models function to not load actual models in demo mode

python app.py
```

This will allow you to run the web interface without the actual model prediction functionality, which is useful for UI testing and development.

## Project Structure

```
├── app.py                      # Main Flask application
├── requirements.txt            # Dependencies
├── train_models.py             # Script for training models
├── create_placeholder_models.py # Script to create test models
├── models/                     # Saved ML models
│   ├── tuberculosis_model.h5
│   ├── brain_tumor_model.h5
│   └── fracture_model.h5
├── static/                     # Static files (CSS, JS, etc.)
├── templates/                  # HTML templates
│   ├── index.html
│   ├── train.html
│   └── about.html
└── data/                       # Training data (when available)
    ├── tuberculosis/
    ├── brain_tumor/
    └── fracture/
```

## Usage

1. Start the application:

```bash
python app.py
```

2. Open your web browser and navigate to `http://localhost:5000`

3. Select the type of detection you want to perform

4. Upload a medical image or drag and drop it into the designated area

5. Click "Analyze Image" to get the prediction results

## Training Custom Models

To train custom models:

1. Organize your training data in the following structure:

```
data/
└── [condition]/
    ├── normal/
    │   └── [normal images]
    └── [abnormal]/
        └── [abnormal images]
```

2. Run the training script:

```bash
python train_models.py
```

Or use the web interface at `/train` to upload and train models through the UI.

## Requirements

- Python 3.7+
- TensorFlow 2.9.0
- Flask 2.0.1
- OpenCV
- NumPy
- Pillow

## Disclaimer

This application is intended for educational and research purposes only. It is not a substitute for professional medical diagnosis or advice. The predictions made by this system should be verified by qualified healthcare professionals. No medical decisions should be made based solely on the output of this application.

## License

This project is licensed under the MIT License - see the LICENSE file for details. 