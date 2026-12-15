import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import time
from datetime import datetime
from typing import List, Tuple, Dict, Any, Optional

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Constants
IMG_SIZE: int = 224
BATCH_SIZE: int = 32
EPOCHS: int = 10
LEARNING_RATE: float = 0.0001
DEVICE: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data directories
brain_tumor_data_dir: str = 'brain_tumor_dataset/brain_tumor_dataset'
fracture_data_dir: str = 'fractured_dataset/fractured_dataset'
tuberculosis_data_dir: str = 'TB_Chest_Database/TB_Chest_Database'

# Class names for each dataset
brain_tumor_classes: List[str] = ['no', 'yes']
fracture_classes: List[str] = ['no', 'yes']
tuberculosis_classes: List[str] = ['no', 'yes']

class MedicalImageDataset(Dataset):
    def __init__(self, image_paths: List[str], labels: List[int], transform: Optional[transforms.Compose] = None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def create_model(num_classes: int = 2) -> nn.Module:
    model = models.resnet50(pretrained=True)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes)
    )
    return model.to(DEVICE)

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], save_path: str) -> Tuple[float, float, float]:
    """
    Plot and save confusion matrix with enhanced visualization
    """
    start_time = time.time()
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Calculate metrics
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Create figure and axis
    plt.figure(figsize=(12, 10))
    
    # Plot confusion matrix using seaborn
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    
    # Add labels and title
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix\n' + 
              f'Accuracy: {accuracy:.2%}\n' +
              f'Sensitivity: {sensitivity:.2%}\n' +
              f'Specificity: {specificity:.2%}')
    
    # Save the plot
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    end_time = time.time()
    print(f"Confusion matrix generation took {end_time - start_time:.2f} seconds")
    
    return accuracy, sensitivity, specificity

def train_model(data_dir: str, model_name: str, img_size: Tuple[int, int] = (224, 224), 
                batch_size: int = 32, epochs: int = 10) -> Dict[str, float]:
    """
    Train a model for a specific medical condition
    """
    start_time = time.time()
    print(f"\nStarting training for {model_name} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Data augmentation and normalization
    transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    image_paths: List[str] = []
    labels: List[int] = []
    
    # Get class names based on model type
    if model_name == 'brain_tumor':
        class_names = brain_tumor_classes
    elif model_name == 'fracture':
        class_names = fracture_classes
    else:  # tuberculosis
        class_names = tuberculosis_classes
    
    for class_idx, class_name in enumerate(class_names):
        class_path = os.path.join(data_dir, class_name)
        if os.path.exists(class_path):
            for img_name in os.listdir(class_path):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(class_path, img_name))
                    labels.append(class_idx)
    
    if not image_paths:
        raise ValueError(f"No images found in {data_dir}. Please check the directory structure.")
    
    print(f"Found {len(image_paths)} images in {data_dir}")
    print(f"Class distribution: {dict(zip(class_names, [labels.count(i) for i in range(len(class_names))]))}")
    
    # Split dataset
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Create datasets
    train_dataset = MedicalImageDataset(train_paths, train_labels, transform=transform)
    val_dataset = MedicalImageDataset(val_paths, val_labels, transform=transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    model = create_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    best_val_acc = 0.0
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds: List[int] = []
        all_labels: List[int] = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'models/{model_name}_model.pth')
    
    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # Generate and save confusion matrix
    print("\nGenerating confusion matrix...")
    accuracy, sensitivity, specificity = plot_confusion_matrix(
        np.array(all_labels),
        np.array(all_preds),
        class_names=['Normal', 'Abnormal'],
        save_path=f'models/{model_name}_confusion_matrix.png'
    )
    
    # Save performance metrics
    metrics = {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'training_time': time.time() - start_time
    }
    
    with open(f'models/{model_name}_metrics.txt', 'w') as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Training Time: {metrics['training_time']:.2f} seconds\n")
        f.write(f"Accuracy: {metrics['accuracy']:.2%}\n")
        f.write(f"Sensitivity: {metrics['sensitivity']:.2%}\n")
        f.write(f"Specificity: {metrics['specificity']:.2%}\n")
    
    print(f"\nTraining completed for {model_name}")
    print(f"Total training time: {metrics['training_time']:.2f} seconds")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Sensitivity: {metrics['sensitivity']:.2%}")
    print(f"Specificity: {metrics['specificity']:.2%}")
    
    return metrics

def main() -> None:
    # Define the data directories for each condition
    data_dirs = {
        'tuberculosis': tuberculosis_data_dir,
        'brain_tumor': brain_tumor_data_dir,
        'fracture': fracture_data_dir
    }
    
    # Create results directory
    os.makedirs('models', exist_ok=True)
    
    # Train models for each condition
    results: Dict[str, Dict[str, float]] = {}
    for condition, data_dir in data_dirs.items():
        print(f"\n{'='*50}")
        print(f"Training model for {condition}...")
        metrics = train_model(data_dir, condition)
        results[condition] = metrics
        print(f"{'='*50}\n")
    
    # Save overall results
    with open('models/overall_results.txt', 'w') as f:
        f.write("Overall Training Results\n")
        f.write("=" * 50 + "\n\n")
        for condition, metrics in results.items():
            f.write(f"Model: {condition}\n")
            f.write(f"Training Time: {metrics['training_time']:.2f} seconds\n")
            f.write(f"Accuracy: {metrics['accuracy']:.2%}\n")
            f.write(f"Sensitivity: {metrics['sensitivity']:.2%}\n")
            f.write(f"Specificity: {metrics['specificity']:.2%}\n")
            f.write("-" * 50 + "\n")

if __name__ == '__main__':
    main() 