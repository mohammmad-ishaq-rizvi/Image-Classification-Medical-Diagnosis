import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def create_placeholder_model(model_name, input_shape=(224, 224, 3), num_classes=2):
    """Create a simple placeholder model for testing"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    # Generate and save some random weights
    print(f"Creating placeholder model for {model_name}...")
    os.makedirs('models', exist_ok=True)
    model.save(f'models/{model_name}_model.h5')
    print(f"Model saved to models/{model_name}_model.h5")
    
    return model

if __name__ == "__main__":
    print("Creating placeholder models for testing...")
    
    # Create placeholder models for each medical condition
    create_placeholder_model('tuberculosis')
    create_placeholder_model('brain_tumor')
    create_placeholder_model('fracture')
    
    print("All placeholder models created successfully!")
    print("Note: These are untrained models intended for testing only.")
    print("For actual use, please train proper models with real medical data.") 