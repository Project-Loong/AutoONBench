"""
Network Modeling tools
For optical network modeling
"""
import os
import numpy as np
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from .base_tool import BaseTool
from .rag_tool import RAGTool


def load_field_trial_dataset(path: str, verbose: bool = False):
    """
    Load field trial dataset
    
    Args:
        path: Path to the dataset file (.npz)
        verbose: Whether to print dataset information
        
    Returns:
        Dictionary containing 'settings' and 'q_values' arrays
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    
    data = np.load(path, allow_pickle=True)
    if verbose:
        print("Loaded keys:", data.files)
        print("settings:", data['settings'].shape, type(data['settings']))
        print("q_values:", data['q_values'].shape, type(data['q_values']))
    
    return {
        'settings': data['settings'],
        'q_values': data['q_values']
    }


class ReadDataset(BaseTool):
    """
    Read dataset tool for training data (first 13000 samples)
    
    For reading training dataset for network modeling
    """
    
    def __init__(self, dataset_path: str = "./dataset/field_trial_dataset.npz"):
        """
        Initialize ReadDataset tool
        
        Args:
            dataset_path: Path to the dataset file
        """
        super().__init__(
            name="read_dataset",
            description="Read training dataset for network modeling. Returns settings and Q-values for the first 13000 samples. Can return data in numerical format or human-readable string format for LLM analysis."
        )
        self.dataset_path = dataset_path
        self._dataset = None
    
    def _load_dataset(self):
        """Lazy load dataset"""
        if self._dataset is None:
            self._dataset = load_field_trial_dataset(self.dataset_path)
        return self._dataset
    
    def _execute(
        self, 
        start_idx: int = 0, 
        end_idx: int = 13000, 
        format: str = "string",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Read dataset within specified index range
        
        Args:
            start_idx: Start index (inclusive, default: 0)
            end_idx: End index (exclusive, default: 13000)
            format: Output format - "string" for human-readable text, "numeric" for numerical arrays
            **kwargs: Other parameters
            
        Returns:
            Dictionary containing settings and q_values in the specified format
        """
        dataset = self._load_dataset()
        settings = dataset['settings']
        q_values = dataset['q_values']
        
        # Validate indices
        total_samples = len(settings)
        if start_idx < 0:
            start_idx = 0
        if end_idx > total_samples:
            end_idx = total_samples
        if start_idx >= end_idx:
            raise ValueError(f"Invalid index range: start_idx ({start_idx}) >= end_idx ({end_idx})")
        
        # Limit to first 13000 samples for training
        if end_idx > 13000:
            end_idx = 13000
        if start_idx >= 13000:
            raise ValueError("Training dataset only contains first 13000 samples. start_idx must be < 13000")
        
        # Limit: Each call can retrieve at most 10 samples
        if end_idx - start_idx > 10:
            raise ValueError(f"Each call to read_dataset can retrieve at most 10 samples. Requested {end_idx - start_idx} samples. Please adjust start_idx and end_idx.")
        
        # Extract data
        settings_subset = settings[start_idx:end_idx]
        q_values_subset = q_values[start_idx:end_idx]
        
        if format == "string":
            # Return human-readable string format for LLM
            result_lines = []
            result_lines.append(f"Dataset: {end_idx - start_idx} samples (indices {start_idx} to {end_idx-1})")
            result_lines.append(f"\nEach sample contains:")
            result_lines.append(f"- Settings: 12 values [gain[0-5], tilt[0-5]] for 6 EDFAs")
            result_lines.append(f"- Q-values: 5 values [Q1, Q2, Q3, Q4, Q5] for 5 channels")
            result_lines.append(f"\nSample data (first 15 samples):")
            
            for i in range(min(15, len(settings_subset))):
                result_lines.append(f"\nSample {start_idx + i}:")
                result_lines.append(f"  Settings: {settings_subset[i].tolist()}")
                result_lines.append(f"  Q-values: {q_values_subset[i].tolist()}")
            
            if len(settings_subset) > 15:
                result_lines.append(f"\n... (and {len(settings_subset) - 15} more samples)")
            
            return {
                "format": "string",
                "num_samples": len(settings_subset),
                "start_idx": start_idx,
                "end_idx": end_idx,
                "data": "\n".join(result_lines)
            }
        else:
            # Return numerical format
            return {
                "format": "numeric",
                "num_samples": len(settings_subset),
                "start_idx": start_idx,
                "end_idx": end_idx,
                "settings": settings_subset.tolist(),
                "q_values": q_values_subset.tolist()
            }
    
    def to_langchain_tool(self):
        """Convert to LangChain tool"""
        tool_instance = self
        
        @tool
        def read_dataset(start_idx: int = 0, end_idx: int = 10, format: str = "string") -> Dict[str, Any]:
            """Read training dataset for network modeling. Returns settings and Q-values for samples in the specified index range (up to first 13000 samples). IMPORTANT: Each call can retrieve at most 10 samples (end_idx - start_idx <= 10).

            Args:
                start_idx (int): Start index (inclusive, default: 0). Must be < 13000.
                end_idx (int): End index (exclusive, default: 10). Must be <= 13000. The difference between end_idx and start_idx must be <= 10.
                format (str): Output format - "string" for human-readable text for LLM analysis, "numeric" for numerical arrays (default: "string").

            Returns:
                Dict[str, Any]: Dictionary containing:
                - If format="string": human-readable text with sample data
                - If format="numeric": numerical arrays of settings and q_values
            """
            return tool_instance._execute(start_idx=start_idx, end_idx=end_idx, format=format)
        
        return read_dataset


class ValidateDataset(BaseTool):
    """
    Validate dataset tool for test data (last 291 samples)
    
    For reading test dataset settings for model validation
    """
    
    def __init__(self, dataset_path: str = "./dataset/field_trial_dataset.npz"):
        """
        Initialize ValidateDataset tool
        
        Args:
            dataset_path: Path to the dataset file
        """
        super().__init__(
            name="validate_dataset",
            description="Read test dataset settings for model validation. Returns settings from the last 291 samples (test set) for which the agent needs to predict Q-values."
        )
        self.dataset_path = dataset_path
        self._dataset = None
    
    def _load_dataset(self):
        """Lazy load dataset"""
        if self._dataset is None:
            self._dataset = load_field_trial_dataset(self.dataset_path)
        return self._dataset
    
    def _execute(self, num_samples: int = 20, **kwargs) -> Dict[str, Any]:
        """
        Read test dataset settings
        
        Args:
            num_samples: Number of test samples to return (default: 20, max: 291)
            **kwargs: Other parameters
            
        Returns:
            Dictionary containing test settings
        """
        dataset = self._load_dataset()
        settings = dataset['settings']
        
        # Test set is the last 291 samples (indices 13000-13290)
        test_start_idx = 13000
        
        if num_samples > 291:
            num_samples = 291
        
        # Extract test settings
        test_settings = settings[test_start_idx:test_start_idx + num_samples]
        
        return {
            "num_samples": num_samples,
            "start_idx": test_start_idx,
            "end_idx": test_start_idx + num_samples,
            "settings": test_settings.tolist(),
            "note": "These are test set settings. You need to predict the corresponding Q-values for these settings."
        }
    
    def to_langchain_tool(self):
        """Convert to LangChain tool"""
        tool_instance = self
        
        @tool
        def validate_dataset(num_samples: int = 20) -> Dict[str, Any]:
            """Read test dataset settings for model validation. Returns settings from the test set for which you need to predict Q-values.

            Args:
                num_samples (int): Number of test samples to return (default: 20, maximum: 291).

            Returns:
                Dict[str, Any]: Dictionary containing test settings (12-dimensional settings for each sample).
            """
            return tool_instance._execute(num_samples=num_samples)
        
        return validate_dataset


class SavePredictions(BaseTool):
    """
    Save predictions tool
    
    For saving model predictions to a file
    """
    
    def __init__(self, output_directory: str = "./results"):
        """
        Initialize SavePredictions tool
        
        Args:
            output_directory: Directory to save prediction files
        """
        super().__init__(
            name="save_predictions",
            description="Save model predictions to a JSON file. The predictions should be a list of lists, where each inner list contains 5 Q-factor values for one test sample."
        )
        self.output_directory = output_directory
        os.makedirs(output_directory, exist_ok=True)
    
    def _execute(self, predictions: List[List[float]], filename: str = "predictions.json", **kwargs) -> Dict[str, Any]:
        """
        Save predictions to a JSON file
        
        Args:
            predictions: List of lists, where each inner list contains 5 Q-factor values
            filename: Output filename (default: "predictions.json")
            **kwargs: Other parameters
            
        Returns:
            Dictionary containing save status and file path
        """
        # Validate predictions format
        if not isinstance(predictions, list):
            raise TypeError(f"predictions must be a list, got {type(predictions)}")
        
        if len(predictions) == 0:
            raise ValueError("predictions list cannot be empty")
        
        # Validate each prediction
        for i, pred in enumerate(predictions):
            if not isinstance(pred, list):
                raise TypeError(f"Each prediction must be a list, got {type(pred)} at index {i}")
            if len(pred) != 5:
                raise ValueError(f"Each prediction must contain exactly 5 Q-factor values, got {len(pred)} at index {i}")
            if not all(isinstance(x, (int, float)) for x in pred):
                raise TypeError(f"All Q-factor values must be numbers, got non-numeric values at index {i}")
        
        # Ensure filename ends with .json
        if not filename.endswith('.json'):
            filename = filename + '.json'
        
        # Create full file path
        file_path = os.path.join(self.output_directory, filename)
        
        # Save to JSON file
        import json
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(predictions, f, indent=2, ensure_ascii=False)
        
        return {
            "status": "success",
            "file_path": file_path,
            "num_predictions": len(predictions),
            "message": f"Successfully saved {len(predictions)} predictions to {file_path}"
        }
    
    def to_langchain_tool(self):
        """Convert to LangChain tool"""
        tool_instance = self
        
        @tool
        def save_predictions(predictions: List[List[float]], filename: str = "predictions.json") -> Dict[str, Any]:
            """Save model predictions to a JSON file. The predictions should be a list of lists, where each inner list contains 5 Q-factor values for one test sample.

            Args:
                predictions (List[List[float]]): List of predictions, where each prediction is a list of 5 Q-factor values.
                filename (str): Output filename (default: "predictions.json"). Will be saved in the results directory.

            Returns:
                Dict[str, Any]: Dictionary containing save status, file path, and number of predictions saved.
            """
            return tool_instance._execute(predictions=predictions, filename=filename)
        
        return save_predictions


def get_network_modeling_tools(rag_directory: str = "./docs", dataset_path: str = "./dataset/field_trial_dataset.npz", output_directory: str = "./results") -> List[BaseTool]:
    """
    Get all tools for network modeling
    
    Args:
        rag_directory: RAG document directory path
        dataset_path: Path to the dataset file
        output_directory: Directory to save prediction files
        
    Returns:
        List of tools
    """
    return [
        ReadDataset(dataset_path=dataset_path),
        ValidateDataset(dataset_path=dataset_path),
        SavePredictions(output_directory=output_directory),
        RAGTool(rag_directory=rag_directory),
    ]

