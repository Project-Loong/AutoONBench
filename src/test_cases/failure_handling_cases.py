"""
Failure Handling Test Cases
"""
from typing import Dict, Any, List
from .base_test_case import BaseTestCase, TaskType


class FailureHandlingCase1(BaseTestCase):
    """
    Case1: Identify the fault location and type. A soft failure at OA4.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="FH_001",
            task_type=TaskType.FAILURE_HANDLING,
            description="Identify the fault location and type. The alarm shows the QoT is degraded at the receiver. The reason is the amplifier OA4 is malfunctioning.",
            expected_workflow=[
                "First, use the search_and_answer tool to query the failure handling guide in the documents.",
                "Step 1: Use the query_rx_q_factor tool to query the Q-factor at the receiver, and identify it is a soft failure."
                "Step 2: query the input power and output power of each OA, and calculate the real gain and attenuation of each OA and fiber."
                "Step 3: Use the query_standard_parameters tool to get the standard values. Compare the real gains and attenuations to the standard values, and identify the malfunctioning device is OA4."
                "Summarize the results."
            ]
        )
    
    def get_prompt(self) -> str:
        return """The case_id is "FH_001". Analyze network status and locate the fault in the optical network.
                    Obey the failure handling guide in the documents. After finishing the workflow, summarize the results."""

    def get_expected_output(self) -> Dict[str, Any]:
        return "Since the gain of OA4 is much lower than the standard value. The fault is located at OA4."


class FailureHandlingCase2(BaseTestCase):
    """
    Case2: Identify the fault location and type. A hard failure at Fiber2.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="FH_002",
            task_type=TaskType.FAILURE_HANDLING,
            description="Identify the fault location and type. The alarm shows the link is outage at the receiver. The reason is the malfunction at Fiber2.",
            expected_workflow=[
                "First, use the search_and_answer tool to query the failure handling guide in the documents.",
                "Step 1: Use the query_rx_q_factor tool to query the Q-factor at the receiver, and identify it is a hard failure."
                "Step 2: query the input power and output power of each OA, and identify the first OA with power loss is OA3."
                "Step 3: Since both the input power and output power of OA3 are below -20 dBm, the hard failure is localized as a fiber cut at Fiber2"
                "Summarize the results."
            ]
        )
    
    def get_prompt(self) -> str:
        return """The case_id is "FH_002". Analyze network status and locate the fault in the optical network.
                    Obey the failure handling guide in the documents. After finishing the workflow, summarize the results."""

    def get_expected_output(self) -> Dict[str, Any]:
        return "Since the first power loss happens at OA3. The fault is located between OA2 and OA3, which is possibly at Fiber2."

class FailureHandlingCase3(BaseTestCase):
    """
    Case3: Identify the fault location and type. A soft failure at Fiber3.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="FH_003",
            task_type=TaskType.FAILURE_HANDLING,
            description="Identify the fault location and type. The alarm shows the QoT is degraded at the receiver. The reason is the Fiber3 is malfunction.",
            expected_workflow=[
                "First, use the search_and_answer tool to query the failure handling guide in the documents.",
                "Step 1: Use the query_rx_q_factor tool to query the Q-factor at the receiver, and identify it is a soft failure."
                "Step 2: query the input power and output power of each OA, and calculate the real gain and attenuation of each OA and fiber."
                "Step 3: Use the query_standard_parameters tool to get the standard values. Compare the real gains and attenuations to the standard values, and identify the malfunctioning device is Fiber3."
                "Summarize the results."
            ]
        )

    def get_prompt(self) -> str:
        return """The case_id is "FH_003". Analyze network status and locate the fault in the optical network.
                    Obey the failure handling guide in the documents. After finishing the workflow, summarize the results."""

    def get_expected_output(self) -> Dict[str, Any]:
        return "Since the gain of OA4 is much lower than the standard value. The fault is located as a soft failure at Fiber3."

class FailureHandlingCase4(BaseTestCase):
    """
    Case4: Identify the fault location and type. A hard failure at OA2.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="FH_004",
            task_type=TaskType.FAILURE_HANDLING,
            description="Identify the fault location and type. The alarm shows the link is outage. The reason is the OA2 is malfunction.",
            expected_workflow=[
                "First, use the search_and_answer tool to query the failure handling guide in the documents.",
                "Step 1: Use the query_rx_q_factor tool to query the Q-factor at the receiver, and identify it is a hard failure."
                "Step 2: query the input power and output power of each OA, and identify the first OA with power loss is OA2."
                "Step 3: Since only the output power of OA2 are below -20 dBm, the hard failure is localized as a malfunction at OA2"
                "Summarize the results."
            ]
        )

    def get_prompt(self) -> str:
        return """The case_id is "FH_004". Analyze network status and locate the fault in the optical network.
                    Obey the failure handling guide in the documents. After finishing the workflow, summarize the results."""

    def get_expected_output(self) -> Dict[str, Any]:
        return "Since the output power of OA2 is below -20 dBm (while the input power is not), the hard failure is localized as a malfunction at OA2."

class FailureHandlingCase5(BaseTestCase):
    """
    Case5: Identify the fault location and type. A hard failure at Rx.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="FH_005",
            task_type=TaskType.FAILURE_HANDLING,
            description="Identify the fault location and type. The alarm shows the link is outage. The reason is the Rx is malfunction.",
            expected_workflow=[
                "First, use the search_and_answer tool to query the failure handling guide in the documents.",
                "Step 1: Use the query_rx_q_factor tool to query the Q-factor at the receiver, and identify it is a hard failure."
                "Step 2: query the input power and output power of each OA, and identify that no power loss happens."
                "Step 3: Since no power loss happens, the hard failure is localized as the malfunction of Rx."
                "Summarize the results."
            ]
        )
    
    def get_prompt(self) -> str:
        return """The case_id is "FH_005". Analyze network status and locate the fault in the optical network.
                    Obey the failure handling guide in the documents. After finishing the workflow, summarize the results."""

    def get_expected_output(self) -> Dict[str, Any]:
        return "Since the power levels along the entire link are normal and there is no power loss detected, the hard failure is localized at the receiver (Rx)."


def get_failure_handling_cases() -> List[BaseTestCase]:
    """
    Get all Failure Handling test cases
    
    Returns:
        List of Failure Handling test cases
    """
    return [
        FailureHandlingCase1(),
        FailureHandlingCase2(),
        FailureHandlingCase3(),
        FailureHandlingCase4(),
        FailureHandlingCase5(),
    ]

