# ==============================================================================
# PyTorch CNN for MNIST Handwritten Digit Recognition
# Author: MIT Computer Science Professor (AI Expert)
# ==============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import os

# --- 1. CONFIGURATION AND HYPERPARAMETERS ---

# Use GPU if available, otherwise use CPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Core Parameters
INPUT_CHANNELS = 1   # Grayscale image
NUM_CLASSES = 10     # Digits 0-9
LEARNING_RATE = 0.001
BATCH_SIZE = 64
NUM_EPOCHS = 5

# --- 2. DATA LOADING AND PREPROCESSING ---

# Standard MNIST normalization values
# 1. Pipeline for TRAINING data (Includes Augmentation)
train_transform = transforms.Compose([
    transforms.RandomRotation(degrees=10),     # Randomly rotate the image up to 10 degrees
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    #transforms.RandomAffine(translate=(0.1, 0.1)), # Randomly shift the image center
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
# 2. Pipeline for TEST/EVALUATION data (No Augmentation)
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
# Load Datasets
# If running for the first time, 'download=True' will fetch the dataset
# Load Datasets with the new transforms
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=train_transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=test_transform)

# Create DataLoaders for efficient batch processing
train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 3. CNN MODEL DEFINITION (nn.Module) ---

class CNN(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(CNN, self).__init__()
        # Convolutional Layer 1: output size (28-3+2*1)/1 + 1 = 28
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32) # BN layer added here
        # Max Pooling 1: output size 28/2 = 14
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Convolutional Layer 2: output size (14-3+2*1)/1 + 1 = 14
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64) # BN layer added here
        # Max Pooling 2: output size 14/2 = 7
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully Connected Layer: Input size 64 filters * 7 * 7 spatial size
        self.fc = nn.Linear(64 * 7 * 7, num_classes)

    def forward(self, x):
        # First Block: Conv -> ReLU -> Pool
        #x = self.pool1(F.relu(self.conv1(x)))
        # Block 1: Conv -> BN -> ReLU -> Pool
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        # Second Block: Conv -> ReLU -> Pool
        #x = self.pool2(F.relu(self.conv2(x)))
        # Block 2: Conv -> BN -> ReLU -> Pool
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        # Flatten the feature maps for the fully connected layers
        # x.size(0) is the batch size
        x = x.reshape(x.size(0), -1) 
        
        # Final Classification Layer
        x = self.fc(x)
        return x

# Instantiate the model and move it to the device
model = CNN(INPUT_CHANNELS, NUM_CLASSES).to(device)

# --- 4. LOSS FUNCTION AND OPTIMIZER ---

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 5. TRAINING LOOP ---

def train_model():
    model.train() # Set model to training mode
    start_time = time.time()
    
    for epoch in range(NUM_EPOCHS):
        for batch_idx, (data, targets) in enumerate(train_loader):
            # Move batch data to the correct device
            data = data.to(device)
            targets = targets.to(device)

            # Forward pass: Calculate prediction scores
            scores = model(data)
            loss = criterion(scores, targets)

            # Backward pass: Optimization
            optimizer.zero_grad() # Reset gradients from previous step
            loss.backward()       # Compute gradient of the loss
            optimizer.step()      # Update model parameters

            # Print status periodically
            if (batch_idx + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{NUM_EPOCHS}] '
                      f'Batch [{batch_idx+1}/{len(train_loader)}] '
                      f'Loss: {loss.item():.4f}')
    
    end_time = time.time()
    print(f"\nTraining completed in: {(end_time - start_time):.2f} seconds.")

# --- 6. EVALUATION FUNCTION ---

def check_accuracy(loader, model):
    model.eval() # Set model to evaluation mode (e.g., disables Dropout)
    num_correct = 0
    num_samples = 0
    
    with torch.no_grad(): # Disable gradient calculation for efficiency
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            
            scores = model(x)
            # scores.max(1) returns (max_value, index_of_max_value)
            _, predictions = scores.max(1) 
            num_correct += (predictions == y).sum().item()
            num_samples += predictions.size(0)

    accuracy = float(num_correct) / float(num_samples)
    model.train() # Return to training mode
    return accuracy

# --- 7. EXECUTION ---

if __name__ == '__main__':
    print("\n--- Starting Training ---")
    train_model()

    print("\n--- Final Evaluation ---")
    test_accuracy = check_accuracy(test_loader, model)
    print(f'Test Accuracy: {test_accuracy*100:.2f}%') # Expecting > 99%

    # Save the trained model's state dictionary
    MODEL_PATH = 'mnist_pytorch_cnn.pth'
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nModel weights saved to {MODEL_PATH}")