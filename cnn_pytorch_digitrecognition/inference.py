# ==============================================================================
# PyTorch Single Image Prediction Script (predict_digit.py)
# ==============================================================================

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from cnnpytorch import CNN
#from your_model_script import CNN # Import the CNN class definition

# --- Configuration ---
MODEL_PATH = 'mnist_pytorch_cnn.pth'
IMAGE_PATH = 'my_digit_7.png'  # <--- **CHANGE THIS TO YOUR FILE NAME**
NUM_CLASSES = 10
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 1. Define the PREPROCESSING pipeline ---
# Must match the training pipeline exactly (ToTensor() and Normalize)
transform_pipeline = transforms.Compose([
    transforms.Grayscale(num_output_channels=1), # Ensure single channel
    transforms.Resize((28, 28)),                # Resize to 28x28
    # 3. Apply a slight contrast enhancement
    #transforms.ColorJitter(brightness=0.1, contrast=0.5),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: 1 - x),
    transforms.Normalize((0.1307,), (0.3081,))  # **CRITICAL: Use same mean/std**
])

import numpy as np

def crop_and_center(image_pil):
    """Crops the image to the bounding box of non-white pixels (ink) and centers it."""
    # Convert PIL image to NumPy array for processing (black ink on white paper)
    img_np = np.array(image_pil, dtype=np.uint8)
    
    # Find all non-white pixels (where ink is present)
    # MNIST ink is dark/black (value near 0), background is white (value near 255)
    # We threshold for ink (pixels < 200) to ignore noise
    coords = np.argwhere(img_np < 200)
    
    if coords.size == 0:
        # If no ink is found, return the original image
        return image_pil 

    # Determine bounding box (min/max row and column index)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # Crop the NumPy array
    cropped_img_np = img_np[y_min:y_max+1, x_min:x_max+1]
    
    # Pad the cropped image to make it square and center it
    h, w = cropped_img_np.shape
    size = max(h, w) + 4 # Add a small border (4 pixels)
    
    # Create a new white canvas and place the cropped digit in the center
    centered_img_np = np.full((size, size), 255, dtype=np.uint8)
    
    # Calculate offset to center the cropped image
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    
    centered_img_np[y_offset:y_offset+h, x_offset:x_offset+w] = cropped_img_np
    
    return Image.fromarray(centered_img_np)
# --- 2. Load the Model Architecture and Weights ---
def load_model():
    # Instantiate the empty model architecture
    model = CNN(in_channels=1, num_classes=NUM_CLASSES) 
    
    # Load the saved state dictionary (weights)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    
    # Set model to evaluation mode (crucial for inference)
    model.eval() 
    
    return model.to(device)

# --- 3. Prediction Function ---
def predict_image(model, image_path):
    # Load the image using PIL
    try:
        image = Image.open(image_path).convert('L') # Convert to Grayscale immediately
        #image = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return

    # Apply the same transformations used during training
    image_tensor = transform_pipeline(image)
    
    # Add the batch dimension (1, C, H, W)
    # The error 'mat1 and mat2 shapes cannot be multiplied' often stems from forgetting this step!
    image_tensor = image_tensor.unsqueeze(0) 

    # Move the tensor to the correct device
    image_tensor = image_tensor.to(device)

    # Disable gradient calculation for efficiency during inference
    with torch.no_grad():
        # Get the raw output scores (logits)
        output = model(image_tensor)
        
        # Apply Softmax to convert logits to probabilities
        probabilities = F.softmax(output, dim=1)
        
        # Get the predicted class (the index with the highest probability)
        predicted_index = probabilities.argmax(dim=1).item()
        
        # Get the confidence score for the prediction
        confidence = probabilities[0, predicted_index].item()
        
        # Print results
        print("-" * 30)
        print(f"Image File: {image_path}")
        print(f"Predicted Digit: {predicted_index}")
        print(f"Confidence: {confidence*100:.2f}%")
        print("-" * 30)
        
        # Optionally, print the full probability distribution
        # print("Full Probability Distribution:", probabilities.squeeze().tolist())


# --- 4. Execution ---
if __name__ == '__main__':
    # NOTE: Ensure the CNN class definition from your training script is available
    # You might need to change 'from your_model_script import CNN' 
    # to 'from mnist_cnn_pytorch import CNN' if you saved your training code there.
    
    # 1. Load the trained model
    print("Loading model...")
    trained_model = load_model()
    
    # 2. Make a prediction on the custom image
    predict_image(trained_model, IMAGE_PATH)