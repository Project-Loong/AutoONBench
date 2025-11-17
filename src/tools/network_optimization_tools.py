"""
Network Optimization tools interface
For optical network optimization, such as amplifier gain, tilt adjustment, etc.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import joblib
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.tools import tool
from .base_tool import BaseTool
from .rag_tool import RAGTool


# ============================================================================
# Neural Network Model Definition (must match training architecture)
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
# Model Loader
# ============================================================================

class ModelLoader:
    """Model loader for neural network simulator"""
    
    def __init__(self, model_directory: str = "./dataset"):
        """
        Initialize model loader
        
        Args:
            model_directory: Directory containing model files
        """
        self.model_directory = model_directory
        self.model = None
        self.scaler_x = None
        self.scaler_y = None
        self.device = None
        self._load_model()
    
    def _load_model(self):
        """Load model and scalers"""
        model_path = os.path.join(self.model_directory, "neural_network.pth")
        scaler_x_path = os.path.join(self.model_directory, "scaler_x_nn.save")
        scaler_y_path = os.path.join(self.model_directory, "scaler_y_nn.save")
        
        # Check if files exist
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not os.path.exists(scaler_x_path):
            raise FileNotFoundError(f"Scaler X file not found: {scaler_x_path}")
        if not os.path.exists(scaler_y_path):
            raise FileNotFoundError(f"Scaler Y file not found: {scaler_y_path}")
        
        # Auto-detect device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model with same architecture as training
        self.model = NeuralNetwork(hidden_dims=[128, 64, 32]).to(self.device)
        
        # Load model weights
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()  # Set to evaluation mode
        
        # Load scalers
        self.scaler_x = joblib.load(scaler_x_path)
        self.scaler_y = joblib.load(scaler_y_path)
    
    def predict(self, settings: List[float]) -> List[float]:
        """
        Predict Q-values for given settings.
        
        Args:
            settings: Input settings, 12-dimensional list [gain1-6, tilt1-6]
            
        Returns:
            Predicted Q-values, 5-dimensional list
        """
        # Convert to numpy array
        if isinstance(settings, list):
            settings = np.array(settings, dtype=np.float32)
        else:
            settings = np.array(settings, dtype=np.float32)
        
        # Handle single sample (1D array) vs batch (2D array)
        single_sample = False
        if settings.ndim == 1:
            single_sample = True
            settings = settings.reshape(1, -1)
        
        # Check input shape
        if settings.shape[1] != 12:
            raise ValueError(f"Expected 12 input features, got {settings.shape[1]}")
        
        # Normalize input
        settings_normalized = self.scaler_x.transform(settings)
        
        # Convert to tensor and move to device
        settings_tensor = torch.tensor(settings_normalized, dtype=torch.float32).to(self.device)
        
        # Predict
        with torch.no_grad():
            q_values_normalized = self.model(settings_tensor).cpu().numpy()
        
        # Denormalize output
        q_values = self.scaler_y.inverse_transform(q_values_normalized)
        
        # Return as list
        if single_sample:
            return q_values.ravel().tolist()
        
        return q_values.tolist()


# ============================================================================
# Tools
# ============================================================================

class OpticalAmplifierController(BaseTool):
    """
    Optical amplifier controller tool interface
    
    For controlling the gain, tilt of optical amplifiers.
    """
    
    def __init__(self, model_directory: str = "./dataset"):
        """
        Initialize optical amplifier controller
        
        Args:
            model_directory: Directory containing neural network model files
        """
        super().__init__(
            name="optical_amplifier_controller",
            description="For controlling the gain, tilt of optical amplifiers."
        )
        self.model_loader = ModelLoader(model_directory)
    
    def _execute(self, setting_list: List, **kwargs) -> List:
        """
        Execute the optical amplifier control operation.
        
        Args:
            setting_list: A 12-dimensional list of settings for the optical amplifiers. 
                         The first 6 elements are the gains of the 6 optical amplifiers, 
                         the last 6 elements are the tilts of the 6 optical amplifiers.
                         Format: [gain[0], gain[1], gain[2], gain[3], gain[4], gain[5], 
                                  tilt[0], tilt[1], tilt[2], tilt[3], tilt[4], tilt[5]]

            **kwargs: Other parameters.
            
        Returns:
            A list of Q-factors of the 5 channels.
        """
        # Validate input
        if not isinstance(setting_list, list):
            raise TypeError(f"setting_list must be a list, got {type(setting_list)}")
        
        if len(setting_list) != 12:
            raise ValueError(f"setting_list must have 12 elements, got {len(setting_list)}")
        
        # Validate parameter ranges
        gain_ranges = [
            (14, 23),  # gain[0]
            (25, 30),  # gain[1]
            (16, 23),  # gain[2]
            (8, 13),   # gain[3]
            (25, 30),  # gain[4]
            (16, 22),  # gain[5]
        ]
        tilt_range = (-2, 0)  # All tilts
        
        for i in range(6):
            gain = setting_list[i]
            if not (gain_ranges[i][0] <= gain <= gain_ranges[i][1]):
                raise ValueError(f"gain[{i}] must be in range [{gain_ranges[i][0]}, {gain_ranges[i][1]}], got {gain}")
        
        for i in range(6, 12):
            tilt = setting_list[i]
            if not (tilt_range[0] <= tilt <= tilt_range[1]):
                raise ValueError(f"tilt[{i-6}] must be in range [{tilt_range[0]}, {tilt_range[1]}], got {tilt}")
        
        # Predict Q-factors using neural network
        try:
            q_factors = self.model_loader.predict(setting_list)
            return q_factors
        except Exception as e:
            raise RuntimeError(f"Failed to predict Q-factors: {str(e)}")


    def to_langchain_tool(self):
        """Convert to LangChain tool"""
        tool_instance = self
        
        @tool
        def optical_amplifier_controller(setting_list: List) -> List:
            """Control the 6 optical amplifiers in the link, including gain adjustment and tilt adjustment.

            Args:
                setting_list: A 12-dimensional configuration list for the 6 optical amplifiers in the link, which is represented as: setting_list = [gain[0], gain[1], gain[2], gain[3], gain[4], gain[5], tilt[0], tilt[1], tilt[2], tilt[3], tilt[4], tilt[5]]. The adjustable range of each parameter is listed as follow with a step size of 0.1 dB: gain[0]'s range is [14,23]; gain[1]'s range is [25,30]; gain[2]'s range is [16,23]; gain[3]'s range is [8,13]; gain[4]'s range is [25,30]; gain[5]'s range is [16,22]. All tilts (tilt[0]~tilt[5])'s range is [-2,0].

            Returns:
                A list of Q-factors of the 5 signals in the 5 channels.
            """
            return tool_instance._execute(setting_list=setting_list)
        
        return optical_amplifier_controller


def get_network_optimization_tools(rag_directory: str = "./docs", model_directory: str = "./dataset") -> List[BaseTool]:
    """
    Get all tools for network optimization
    
    Args:
        rag_directory: RAG document directory path
        model_directory: Neural network model directory path
        
    Returns:
        List of tools
    """
    return [
        OpticalAmplifierController(model_directory=model_directory),
        RAGTool(rag_directory=rag_directory),
    ]

