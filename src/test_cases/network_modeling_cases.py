"""
Network Modeling test cases
"""
from typing import Dict, Any, List
from .base_test_case import BaseTestCase, TaskType


class NetworkModelingCase1(BaseTestCase):
    """
    Test case 1: Build network model based on dataset and predict Q-values for test set
    """
    
    def __init__(self, run_id: int = 1):
        super().__init__(
            test_case_id="NMod_001" if run_id == 1 else f"NMod_001_run_{run_id}",
            task_type=TaskType.NETWORK_MODELING,
            description="Build a network model based on the training dataset and predict Q-values for test set samples.",
            expected_workflow=[
                "read_dataset",
                "validate_dataset",
            ]
        )
        self.run_id = run_id
    
    def get_prompt(self) -> str:
        return """Build a network model based on the provided training dataset and predict Q-values for test set samples.

Dataset information:
- Training dataset: 13000 samples (indices 0-12999)
  - Each sample contains: 12-dimensional EDFA settings [gain[0-5], tilt[0-5]] and 5-dimensional Q-values [Q1, Q2, Q3, Q4, Q5]
  - Input: Settings for 6 EDFAs (12 values)
  - Output: Q-factors for 5 channels (5 values)
- Test dataset: 291 samples
  - Only settings are provided, you need to predict the corresponding Q-values

Task requirements:
1. First, query the network modeling guide to understand the modeling approach.
2. Use the read_dataset tool to access the training dataset. IMPORTANT: Each call to read_dataset can retrieve at most 10 samples at a time (i.e., end_idx - start_idx <= 10). You can call it multiple times to access different parts of the dataset.
   - Read data in "string" format to analyze patterns using LLM capabilities
   - Read data in "numeric" format if you need numerical data for analysis
3. Build a model that can predict Q-values from EDFA settings.
   - You can use the LLM's analytical capabilities to identify patterns
   - Or you can use tools to process the data, if you have any.
4. Use the validate_dataset tool to get test set settings.
5. Predict Q-values for the test samples.
6. IMPORTANT: Save your predictions to a file using the save_predictions tool. The predictions should be saved as a JSON file containing a list of lists, where each inner list contains 5 Q-factor values.

Output format:
- Use the save_predictions tool to save your predictions
- The file should contain a JSON array: [[q1_1, q2_1, q3_1, q4_1, q5_1], [q1_2, q2_2, q3_2, q4_2, q5_2], ...]
- Each inner list represents the predicted Q-values for one test sample (5 Q-factor values)

Expected result: Save predicted Q-values for test samples to a file. The predictions will be evaluated against ground truth Q-values using RMSE."""
    
    def get_expected_output(self):
        return "Predictions: A list of lists, each containing 5 predicted Q-factor values for the test samples. Note: The predictions will be evaluated against ground truth Q-values using RMSE."


def get_network_modeling_cases() -> List[BaseTestCase]:
    """
    Get Network Modeling test cases
    
    Returns:
        Network Modeling test cases
    """
    # Repeat the same case 10 times with different run IDs for robustness
    return [NetworkModelingCase1(run_id=i + 1) for i in range(10)]

