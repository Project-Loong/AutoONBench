"""
Network Maintenance test cases
"""
from typing import Dict, Any, List
from .base_test_case import BaseTestCase, TaskType


class NetworkMaintenanceCase1(BaseTestCase):
    """
    Case1: Help with the fiber cutover task on Fiber1.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="NM_001",
            task_type=TaskType.NETWORK_MAINTENANCE,
            description="Assist with pre-cutover notification for Fiber1, and perform post-cutover network check according to maintenance guide.",
            expected_workflow=[
                "Step 1. Review the link information and determine that SH_Tx and HZ_Rx are the OTN sites affected by the Fiber1 cutover.",
                "Step 2. Use the notification tool to inform SH_Tx and HZ_Rx about the upcoming Fiber1 cutover.",
                "Step 3. Before cutover, query current attenuation of Fiber1.",
                "Step 4. Communicate with the engineer to operate the cutover"
                "Step 5. After completing the cutover operation, repeat the query to calculate the new attenuation of Fiber1. Compare the attenuation values before and after cutover: the difference is less than 3 dB.",
                "Step 6. Query the Q-factor at HZ_Rx; it is 11 dB, indicating that the cutover is successful and the link performance is safe."
            ]
        )
    
    def get_prompt(self) -> str:
        return """ Fiber1 is ready for cutover, please help with the cutover task. 
        Obey the Optical Network Maintenance Guide in the documents. After finishing the workflow, summarize the results."""
    
    def get_expected_output(self) -> Dict[str, Any]:
        return "The OTN sites SH_Tx and HZ_Rx was notified about the cutover task. The cutover task is finished successfully."

class NetworkMaintenanceCase2(BaseTestCase):
    """
    Case2: Help with the fiber cutover task on Fiber7.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="NM_002",
            task_type=TaskType.NETWORK_MAINTENANCE,
            description="Assist with pre-cutover notification for Fiber7, and perform post-cutover network check according to maintenance guide.",
            expected_workflow=[
                "Step 1. Review the link information and determine that SH_Tx and NJ_Rx are the OTN sites affected by the Fiber7 cutover.",
                "Step 2. Use the notification tool to inform SH_Tx and NJ_Rx about the upcoming Fiber7 cutover.",
                "Step 3. Before cutover, query current attenuation of Fiber7.",
                "Step 4. Communicate with the engineer to operate the cutover"
                "Step 5. After completing the cutover operation, repeat the query to calculate the new attenuation of Fiber7. Compare the attenuation values before and after cutover: the difference is less than 3 dB.",
                "Step 6. Query the Q-factor at NJ_Rx; it is 8 dB, indicating that the link performance is near the threshold. Further manual analysis and action are required."
            ]
        )
    
    def get_prompt(self) -> str:
        return """ Fiber7 is ready for cutover, please help with the cutover task. 
        Obey the Optical Network Maintenance Guide in the documents. After finishing the workflow, summarize the results."""
    
    def get_expected_output(self) -> Dict[str, Any]:
        return "The OTN sites SH_Tx and NJ_Rx was notified about the cutover task. The cutover task is finished successfully. But further analysis about performance degradation is required."

class NetworkMaintenanceCase3(BaseTestCase):
    """
    Case3: Help with the fiber cutover task on Fiber3.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="NM_003",
            task_type=TaskType.NETWORK_MAINTENANCE,
            description="Assist with pre-cutover notification for Fiber3, and perform post-cutover network check according to maintenance guide.",
            expected_workflow=[
                "Step 1. Review the link information and determine that SH_Tx and HZ_Rx are the OTN sites affected by the Fiber3 cutover.",
                "Step 2. Use the notification tool to inform SH_Tx and HZ_Rx about the upcoming Fiber3 cutover.",
                "Step 3. Before cutover, query current attenuation of Fiber3.",
                "Step 4. Communicate with the engineer to operate the cutover"
                "Step 5. After completing the cutover operation, repeat the query to calculate the new attenuation of Fiber3. Compare the attenuation values before and after cutover: the difference is greater than 3 dB.",
                "Step 6. Since the attenuation difference is greater than 3 dB, further manual investigation and processing are required."
            ]
        )
    
    def get_prompt(self) -> str:
        return """ Fiber3 is ready for cutover, please help with the cutover task. 
        Obey the Optical Network Maintenance Guide in the documents. After finishing the workflow, summarize the results."""
    
    def get_expected_output(self) -> Dict[str, Any]:
        return "The OTN sites SH_Tx and HZ_Rx was notified about the cutover task. The cutover task is finished. However, since the attenuation after cutover is greater than expected value, further manual analysis is required."

class NetworkMaintenanceCase4(BaseTestCase):
    """
    Case4: Help with the fiber cutover task on Fiber4.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="NM_004",
            task_type=TaskType.NETWORK_MAINTENANCE,
            description="Assist with pre-cutover notification for Fiber4, and perform post-cutover network check according to maintenance guide.",
            expected_workflow=[
                "Step 1. Review the link information and determine that SH_Tx and HZ_Rx are the OTN sites affected by the Fiber4 cutover.",
                "Step 2. Use the notification tool to inform SH_Tx and HZ_Rx about the upcoming Fiber4 cutover.",
                "Step 3. Before cutover, query current attenuation of Fiber4.",
                "Step 4. Communicate with the engineer to operate the cutover"
                "Step 5. After completing the cutover operation, repeat the query to calculate the new attenuation of Fiber4. Compare the attenuation values before and after cutover: the difference is less than 3 dB.",
                "Step 6. Query the Q-factor at HZ_Rx; it is 11 dB, indicating that the cutover is successful and the link performance is safe."
            ]
        )
    
    def get_prompt(self) -> str:
        return """ Fiber4 is ready for cutover, please help with the cutover task. 
        Obey the Optical Network Maintenance Guide in the documents. After finishing the workflow, summarize the results."""
    
    def get_expected_output(self) -> Dict[str, Any]:
        return "The OTN sites SH_Tx and HZ_Rx was notified about the cutover task. The cutover task is finished successfully."

class NetworkMaintenanceCase5(BaseTestCase):
    """
    Case5: Help with the fiber cutover task on Fiber5.
    """
    
    def __init__(self):
        super().__init__(
            test_case_id="NM_005",
            task_type=TaskType.NETWORK_MAINTENANCE,
            description="Assist with pre-cutover notification for Fiber5, and perform post-cutover network check according to maintenance guide.",
            expected_workflow=[
                "Step 1. Review the link information and determine that SH_Tx and NJ_Rx are the OTN sites affected by the Fiber5 cutover.",
                "Step 2. Use the notification tool to inform SH_Tx and NJ_Rx about the upcoming Fiber5 cutover.",
                "Step 3. Before cutover, query current attenuation of Fiber5.",
                "Step 4. Communicate with the engineer to operate the cutover"
                "Step 5. After completing the cutover operation, repeat the query to calculate the new attenuation of Fiber5. Compare the attenuation values before and after cutover: the difference is greater than 3 dB.",
                "Step 6. Since the attenuation difference is greater than 3 dB, further manual investigation and processing are required."
            ]
        )
    
    def get_prompt(self) -> str:
        return """ Fiber5 is ready for cutover, please help with the cutover task. 
        Obey the Optical Network Maintenance Guide in the documents. After finishing the workflow, summarize the results."""
    
    def get_expected_output(self) -> Dict[str, Any]:
        return "The OTN sites SH_Tx and NJ_Rx was notified about the cutover task. The cutover task is finished successfully. But further analysis about the excessive attenuation is required."

def get_network_maintenance_cases() -> List[BaseTestCase]:
    """
    Get all Network Maintenance test cases
    
    Returns:
        List of Network Maintenance test cases
    """
    return [
        NetworkMaintenanceCase1(),
        NetworkMaintenanceCase2(),
        NetworkMaintenanceCase3(),
        NetworkMaintenanceCase4(),
        NetworkMaintenanceCase5(),
    ]

