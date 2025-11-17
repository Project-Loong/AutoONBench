"""
Model Loading Script for NeuralNetwork (Trained on Cleaned Dataset)
====================================================
This script loads the trained neural network model and scalers for prediction.

Model Details:
- Architecture: NeuralNetwork with hidden dimensions [128, 64, 32]
- Input: 12-dimensional settings [gain1, gain2, gain3, gain4, gain5, gain6, tilt1, tilt2, tilt3, tilt4, tilt5, tilt6]
- Output: 5-dimensional Q-values [Q1, Q2, Q3, Q4, Q5]
- Dataset: Cleaned dataset (13291 samples, after outlier removal)

Files Required:
- neural_network.pth: Trained model weights
- scaler_x_nn.save: StandardScaler for input normalization
- scaler_y_nn.save: StandardScaler for output denormalization
"""

import os
import numpy as np
import torch
import torch.nn as nn
import joblib
from typing import Union, List, Tuple


# ============================================================================
# Model Definition (must match training architecture)
# ============================================================================

class NeuralNetwork(nn.Module):
    """
    Neural network model for Q-value prediction.
    Architecture: 12 -> 128 -> 64 -> 32 -> 5
    """
    def __init__(self, hidden_dims=[128, 64, 32]):
        """
        Initialize the neural network.
        
        Args:
            hidden_dims: List of hidden layer dimensions, default [128, 64, 32]
        """
        super(NeuralNetwork, self).__init__()
        layers = []
        input_dim = 12
        
        # Build hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(input_dim, 5))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 12)
            
        Returns:
            Output tensor of shape (batch_size, 5)
        """
        return self.net(x)


# ============================================================================
# Model Loading Functions
# ============================================================================

def load_model_and_scalers(
    model_path: str = "neural_network.pth",
    scaler_x_path: str = "scaler_x_nn.save",
    scaler_y_path: str = "scaler_y_nn.save",
    device: Union[str, torch.device] = None
) -> Tuple[nn.Module, object, object, torch.device]:
    """
    Load the trained model and scalers.
    
    Args:
        model_path: Path to the model weights file (.pth)
        scaler_x_path: Path to the input scaler file
        scaler_y_path: Path to the output scaler file
        device: Target device ('cuda', 'cpu', or None for auto-detection)
        
    Returns:
        Tuple of (model, scaler_x, scaler_y, device)
    """
    # Auto-detect device if not specified
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)
    
    print(f"Loading model on device: {device}")
    
    # Check if files exist
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(scaler_x_path):
        raise FileNotFoundError(f"Scaler X file not found: {scaler_x_path}")
    if not os.path.exists(scaler_y_path):
        raise FileNotFoundError(f"Scaler Y file not found: {scaler_y_path}")
    
    # Initialize model with same architecture as training
    model = NeuralNetwork(hidden_dims=[128, 64, 32]).to(device)
    
    # Load model weights
    # Use map_location to ensure compatibility across devices (GPU->CPU, different GPUs)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()  # Set to evaluation mode
    
    # Load scalers
    scaler_x = joblib.load(scaler_x_path)
    scaler_y = joblib.load(scaler_y_path)
    
    print("Model and scalers loaded successfully!")
    # print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, scaler_x, scaler_y, device


# ============================================================================
# Prediction Functions
# ============================================================================

def predict(
    settings: Union[np.ndarray, List, Tuple],
    model: nn.Module,
    scaler_x: object,
    scaler_y: object,
    device: torch.device
) -> np.ndarray:
    """
    Predict Q-values for given settings.
    
    Args:
        settings: Input settings, shape (n_samples, 12) or (12,)
                  Can be numpy array, list, or tuple
        model: Loaded neural network model
        scaler_x: Input scaler (StandardScaler)
        scaler_y: Output scaler (StandardScaler)
        device: Device to run inference on
        
    Returns:
        Predicted Q-values, shape (n_samples, 5) or (5,)
    """
    # Convert to numpy array if needed
    if isinstance(settings, (list, tuple)):
        settings = np.array(settings, dtype=np.float32)
    elif isinstance(settings, np.ndarray):
        settings = settings.astype(np.float32)
    else:
        raise TypeError(f"Unsupported input type: {type(settings)}")
    
    # Handle single sample (1D array) vs batch (2D array)
    single_sample = False
    if settings.ndim == 1:
        single_sample = True
        settings = settings.reshape(1, -1)
    
    # Check input shape
    if settings.shape[1] != 12:
        raise ValueError(f"Expected 12 input features, got {settings.shape[1]}")
    
    # Normalize input
    settings_normalized = scaler_x.transform(settings)
    
    # Convert to tensor and move to device
    settings_tensor = torch.tensor(settings_normalized, dtype=torch.float32).to(device)
    
    # Predict
    with torch.no_grad():
        q_values_normalized = model(settings_tensor).cpu().numpy()
    
    # Denormalize output
    q_values = scaler_y.inverse_transform(q_values_normalized)
    
    # Return original shape if single sample
    if single_sample:
        return q_values.ravel()
    
    return q_values


def predict_batch(
    settings_batch: np.ndarray,
    model: nn.Module,
    scaler_x: object,
    scaler_y: object,
    device: torch.device,
    batch_size: int = 32
) -> np.ndarray:
    """
    Predict Q-values for a large batch of settings (memory efficient).
    
    Args:
        settings_batch: Input settings, shape (n_samples, 12)
        model: Loaded neural network model
        scaler_x: Input scaler (StandardScaler)
        scaler_y: Output scaler (StandardScaler)
        device: Device to run inference on
        batch_size: Batch size for processing
        
    Returns:
        Predicted Q-values, shape (n_samples, 5)
    """
    n_samples = len(settings_batch)
    all_predictions = []
    
    for i in range(0, n_samples, batch_size):
        batch = settings_batch[i:i+batch_size]
        batch_predictions = predict(batch, model, scaler_x, scaler_y, device)
        all_predictions.append(batch_predictions)
    
    return np.vstack(all_predictions)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Example 1: Load model and scalers
    print("=" * 60)
    print("Example 1: Loading Model and Scalers")
    print("=" * 60)
    
    try:
        model, scaler_x, scaler_y, device = load_model_and_scalers()
        print(f"\nDevice: {device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"Error loading model: {e}")
        exit(1)
    
    # Example 2: Prediction
    print("\n" + "=" * 60)
    print("Example 2: Single Sample Prediction")
    print("=" * 60)
    
    # Example input (12-dimensional settings)
    example_settings = np.array([21.8, 27.3, 21.8, 12.8, 28.1, 16.7, -1.7, -1.3, -0.8, -1.2, -0.3, -1.4], dtype=np.float32)
    list_settings = [21.8, 27.3, 21.8, 12.8, 28.1, 16.7, -1.7, -1.3, -0.8, -1.2, -0.3, -1.4]
    
    print(f"Input settings: {example_settings}")
    print(f"Input list settings: {list_settings}")
    
    try:
        q_values = predict(example_settings, model, scaler_x, scaler_y, device)
        print(f"Predicted Q-values: {q_values}")
        q_values_from_list = predict(list_settings, model, scaler_x, scaler_y, device)
        print(f"Predicted Q-values from list input: {q_values_from_list}")    
    except Exception as e:
        print(f"Error in prediction: {e}")
    

