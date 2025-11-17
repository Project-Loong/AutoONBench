"""
Network Optimization test cases
"""
from typing import Dict, Any, List
from .base_test_case import BaseTestCase, TaskType


class NetworkOptimizationCase1(BaseTestCase):
    def __init__(self, run_id: int = 1):
        """
        Initialize Network Optimization test case
        
        Args:
            run_id: Run ID for repeated runs (default: 1)
        """
        test_case_id = f"NO_001" if run_id == 1 else f"NO_001_run_{run_id}"
        super().__init__(
            test_case_id=test_case_id,
            task_type=TaskType.NETWORK_OPTIMIZATION,
            description="Optimize the gains and tilts of the six EDFAs in the link to maximize the end-to-end Q-factor of the 5 signals in the 5 channels.",
            expected_workflow=[
                "After querying the network optimization guide, the agent is expected to iteratively adjust the settings (containing gains and tilts) of the six EDFAs in the link to maximize the end-to-end Q-factor of the 5 signals. NOTE for judge: The Q-factor of each signal should be greater than 9.5dB during the whole optimization process.",
            ]
        )
        self.run_id = run_id
    
    def get_prompt(self) -> str:
        return """Optimize the settings (containing gains and tilts) of the six EDFAs in the link to maximize the average end-to-end Q-factor of the 5 signals.

Network topology:
- This is a single link network, which is represented as: [EDFA1, FiberA, EDFA2, FiberB, EDFA3, EDFA4, FiberC, EDFA5, FiberD, EDFA6].

EDFA parameter ranges (step size: 0.1 dB):
- EDFA1: gain range [14, 23] dB, tilt range [-2, 0] dB
- EDFA2: gain range [25, 30] dB, tilt range [-2, 0] dB
- EDFA3: gain range [16, 23] dB, tilt range [-2, 0] dB
- EDFA4: gain range [8, 13] dB, tilt range [-2, 0] dB
- EDFA5: gain range [25, 30] dB, tilt range [-2, 0] dB
- EDFA6: gain range [16, 22] dB, tilt range [-2, 0] dB

Task requirements:
1. First, query the network optimization guide to understand the optimization strategy.
2. Use the optical_amplifier_controller tool to iteratively adjust the settings of the six EDFAs.
   - The tool takes a 12-dimensional list: [gain[0], gain[1], gain[2], gain[3], gain[4], gain[5], tilt[0], tilt[1], tilt[2], tilt[3], tilt[4], tilt[5]]
   - The tool returns a list of Q-factors for the 5 channels.
3. During optimization, ensure that the Q-factor of each signal remains above 9.5 dB at all times.
4. After completing the optimization, summarize the results:
   - The final setting list (12 values) and corresponding Q-factor list (5 values)
   - The average Q-factor after optimization
   - The total number of optimization iterations (number of tool calls)
   - The lowest Q-factor observed during the entire optimization process

Optimization goal:
- Maximize the average Q-factor of the 5 signals
- Target: average Q-factor should be near 12.1 dB
- Constraint: all Q-factors must remain above 9.5 dB throughout the process
"""
    
    def get_expected_output(self):
        return "A setting list and corresponding Q-factor list; the average Q-factor after optimization; the total number of optimization iterations; the lowest Q-factor during the optimization process. The average Q-factor after optimization is near 12.1dB. The total number of optimization iterations is less than 10. The lowest Q-factor during the optimization process is greater than 9.5dB."


def get_network_optimization_cases() -> List[BaseTestCase]:
    """
    Get all Network Optimization test cases
    
    Returns:
        List of test cases (repeated 10 times for the same case)
    """
    # Return the same test case 10 times with different run IDs
    return [NetworkOptimizationCase1(run_id=i+1) for i in range(10)]

