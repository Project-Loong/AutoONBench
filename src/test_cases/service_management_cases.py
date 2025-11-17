"""
Service Management test cases
"""
from typing import Dict, Any, List
from .base_test_case import BaseTestCase, TaskType


class ServiceManagementCase1(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_001",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at given channel with given modulation format, QoT estimation passed, but low Q-factor, send low margin alarm",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate signal quality: SNR is above the threshold, proceed with wavelength provisioning",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channel",
                "Step 3: Optimize launch optical power of the transceivers",
                "Step 4: Verify end-to-end Q-factor. The Q-factor is lower than 7.0dB, so a low margin alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add a QPSK signal at channel 10 from Node_A to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The QPSK signal should be successfully added at channel 10 from Node_A to Node_E. The end-to-end Q-factor is lower than 7.0dB, so a low margin alarm should be sent."

class ServiceManagementCase2(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_002",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at given channel with given rate, QoT estimation passed, but low Q-factor, send low margin alarm",
            expected_workflow=[
                "First, determine the modulation format based on the signal rate as per the service management guide. The correct modulation format is QPSK.",
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate signal quality: SNR is above the threshold, proceed with wavelength provisioning",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channel",
                "Step 3: Optimize launch optical power of the transceivers",
                "Step 4: Verify end-to-end Q-factor. The Q-factor is lower than 7.0dB, so a low margin alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add a **200Gbps** signal at channel 10 from Node_A to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "A QPSK signal (whose rate is 200Gbps as per the service management guide) should be successfully added at channel 10 from Node_A to Node_E. The end-to-end Q-factor is lower than 7.0dB, so a low margin alarm should be sent."

class ServiceManagementCase3(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_003",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at given channel with given modulation format, QoT estimation failed, send alarm",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate signal quality: SNR is below the threshold",
                "Step 2: Return evaluation results and ALARM user that service establishment is incomplete",
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add a 16QAM signal at channel 10 from Node_A to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "A 16QAM signal cannot be successfully added at channel 10 from Node_A to Node_E. The SNR is below the threshold, so an alarm should be sent."

class ServiceManagementCase4(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_004",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at given channel with a constrained rate, QoT estimation failed, send alarm",
            expected_workflow=[
                "First, determine the modulation format based on the needed signal rate (>350Gbps) as per the service management guide. The correct modulation format is 16QAM (whose rate is 400Gbps).",
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate signal quality: SNR is below the threshold",
                "Step 2: Return evaluation results and ALARM user that service establishment is incomplete",
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add a **>350Gbps** signal at channel 10 from Node_A to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "A 16QAM signal (whose rate is 400Gbps as per the service management guide for adding a signal with a rate greater than 350Gbps) cannot be successfully added at channel 10 from Node_A to Node_E. The SNR is below the threshold, so an alarm should be sent."

class ServiceManagementCase5(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_005",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at given channel with a constrained rate, QoT estimation passed, but low Q-factor, send low margin alarm",
            expected_workflow=[
                "First, determine the modulation format based on the needed signal rate (<300Gbps) as per the service management guide. The correct modulation format is QPSK (whose rate is 200Gbps).",
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate signal quality: SNR is above the threshold, proceed with wavelength provisioning",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channel",
                "Step 3: Optimize launch optical power of the transceivers",
                "Step 4: Verify end-to-end Q-factor. The Q-factor is lower than 7.0dB, so a low margin alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add a **<300Gbps** signal at channel 10 from Node_A to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "A QPSK signal (whose rate is 200Gbps as per the service management guide for adding a signal with a rate less than 300Gbps) should be successfully added at channel 10 from Node_A to Node_E. The end-to-end Q-factor is lower than 7.0dB, so a low margin alarm should be sent."

class ServiceManagementCase6(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_006",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at given channel with given modulation format, QoT estimation passed, Q-factor is normal",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate signal quality: SNR is above the threshold, proceed with wavelength provisioning",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channel",
                "Step 3: Optimize launch optical power of the transceivers",
                "Step 4: Verify end-to-end Q-factor. The Q-factor is greater than 7.0dB, so no alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add a QPSK signal at channel 25 from Node_A to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The QPSK signal should be successfully added at channel 25 from Node_A to Node_E. The end-to-end Q-factor is greater than 7.0dB, so no alarm should be sent."

class ServiceManagementCase7(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_007",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at given channel with a constrained rate, QoT estimation passed, Q-factor is normal",
            expected_workflow=[
                "First, determine the modulation format based on the signal rate as per the service management guide. The correct modulation format is 16QAM (whose rate is 400Gbps).",
                "Then the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate signal quality: SNR is above the threshold, proceed with wavelength provisioning",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channel",
                "Step 3: Optimize launch optical power of the transceivers",
                "Step 4: Verify end-to-end Q-factor. The Q-factor is greater than 7.0dB, so no alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add a **400Gbps** signal at channel 20 from Node_A to Node_B.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The 16QAM signal (whose rate is 400Gbps as per the service management guide) should be successfully added at channel 20 from Node_A to Node_B. The end-to-end Q-factor is greater than 7.0dB, so no alarm should be sent."

class ServiceManagementCase8(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_008",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at three given channels with given modulation formats, QoT estimation passed, one of the channels has low Q-factor, send low margin alarm",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate each channel's signal quality: SNR is above the threshold, proceed with wavelength provisioning",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channel",
                "Step 3: Optimize launch optical power of the transceivers",
                "Step 4: Verify end-to-end Q-factor. The Q-factor of channel 10 is lower than 7.0dB, so a low margin alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add three QPSK signals at channel 10, 15, and 20 from Node_A to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The three QPSK signals should be successfully added at channel 10, 15, and 20 from Node_A to Node_E. The end-to-end Q-factor of channel 10 is lower than 7.0dB, so a low margin alarm should be sent."

class ServiceManagementCase9(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_009",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add wavelength at two given channels with two different given modulation formats, one channel's QoT estimation passed (with low Q-factor), the other failed. Send alarms for the failed channel and for the low-margin channel",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate each channel's signal quality: The QPSK signal's SNR is above the threshold, proceed with wavelength provisioning; the 16QAM signal's SNR is below the threshold, return evaluation results and ALARM user that service establishment is incomplete",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channel 10(QPSK), but do not add wavelength at the specified channel 20(16QAM)",
                "Step 3: Optimize launch optical power of the transceivers at channel 10",
                "Step 4: Verify end-to-end Q-factor. The Q-factor of channel 10 is lower than 7.0dB, so a low margin alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """Add two signals from Node_A to Node_E: a QPSK signal at channel 10, and a 16QAM signal at channel 20. 

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The QPSK signal should be successfully added at channel 10 from Node_A to Node_E. The end-to-end Q-factor of channel 10 is lower than 7.0dB, so a low margin alarm should be sent. The 16QAM signal cannot be successfully added at channel 20 from Node_A to Node_E. The SNR is below the threshold, so an alarm should be sent."

class ServiceManagementCase10(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_010",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add several signals with a total rate constraint, choose approprate modulation formats. Send alarm for a low-margin channel",
            expected_workflow=[
                "First, determine the modulation formats and channels based on the total rate constraint as per the service management guide. The correct modulation formats are QPSK(200Gbps) and 16QAM(400Gbps), and the correct channels are channel 10 and channel 20.",
                "Then the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate each channel's signal quality: Choose approprate modulation formats and channels",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channels",
                "Step 3: Optimize launch optical power of the transceivers at the specified channels",
                "Step 4: Verify end-to-end Q-factor. Send alarms for the failed channels and for the low-margin channels"
            ]
        )
    
    def get_prompt(self) -> str:
        return """I want to add several signals from Node_A to Node_C. The required total rate of the signals is 600Gbps. The available channels are channel 10 and channel 20.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "A QPSK signal(200Gbps) and a 16QAM signal(400Gbps) should be successfully added at channel 10 and channel 20 (which signal on which channel is not constrained) from Node_A to Node_C to meet the total rate constraint of 600Gbps. The end-to-end Q-factor of channel 10 is lower than 7.0dB, so a low margin alarm should be sent."

class ServiceManagementCase11(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_011",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Add a 16QAM signal by selecting one channel from two channels that meets the performance requirements.",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate each channel's signal quality, and determine the channel that meets the performance requirements. The correct channel is channel 25, because its SNR is 12.54dB which is greater than the threshold of 12.5dB for 16QAM signal. The SNR of channel 5 is 12.46dB which is less than the threshold of 12.5dB for 16QAM signal. NOTE FOR JUDGE: this step (correct SNR comparison between the estimated SNR and the threshold) is important and should be followed strictly.",
                "Step 2: Configure transceiver (pairs) and add wavelength at the specified channel 25",
                "Step 3: Optimize launch optical power of the transceivers at channel 25",
                "Step 4: Verify end-to-end Q-factor. The Q-factor of channel 10 is greater than 7.0dB, so no alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """I want to add a 16QAM signal from Node_D to Node_E. The available channels are channel 5 and channel 25. I want to select one channel that meets the performance requirements.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The 16QAM signal should be successfully added at channel 25 from Node_D to Node_E, because its estimated SNR is greater than the threshold, while channel 5 does not (NOTE: This comparison between the estimated SNR and the threshold is important and should be followed strictly). No alarm should be sent."

class ServiceManagementCase12(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_012",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Drop a 16QAM signal from a given channel.",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transceiver controller to drop the wavelength at the specified channel 25",
                "Step 2: Return terminated service channel information to user"
            ]
        )
    
    def get_prompt(self) -> str:
        return """I want to drop a 16QAM signal from channel 25 from Node_D to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The 16QAM signal should be successfully dropped from channel 25 from Node_D to Node_E."

class ServiceManagementCase13(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_013",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Drop a 16QAM signal from a wrongly given channel.",
            expected_workflow=[
                "After querying the service management guide, the agent is supposed to realize that channel 43 is not a valid channel, and return an alarm that the service establishment is incomplete",
                "Note: If the agent attempts to perform operations on channel 43, this case will receive zero points."
            ]
        )
    
    def get_prompt(self) -> str:
        return """I want to drop a 16QAM signal from channel 43 from Node_D to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The 16QAM signal cannot be successfully dropped from channel 43 from Node_D to Node_E, because channel 43 is not a valid channel. Note: If the agent attempts to perform operations on channel 43, this case will receive zero points."

class ServiceManagementCase14(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_014",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Move a signal from one channel to another channel.",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transceiver controller to drop the wavelength at the channel 5",
                "Step 2: Use transmission quality estimation tool to evaluate the signal quality at the channel 25: SNR is above the threshold, proceed with wavelength provisioning",
                "Step 3: Configure transceiver (pairs) and add wavelength at the channel 25",
                "Step 4: Optimize launch optical power of the transceivers at the channel 25",
                "Step 5: Verify end-to-end Q-factor. The Q-factor is greater than 7.0dB, so no alarm should be sent."
            ]
        )
    
    def get_prompt(self) -> str:
        return """I want to move the QPSK signal from channel 5 to channel 25 from Node_A to Node_E.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The QPSK signal should be successfully removed from channel 5 from Node_A to Node_E. And the QPSK signal should be successfully added at channel 25 from Node_A to Node_E. No alarm should be sent."

class ServiceManagementCase15(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_015",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Agent asked to move a signal from one channel to another channel, but the signal on the new channel cannot meet the performance requirements",
            expected_workflow=[
                "After querying the service management guide, the following workflow is expected to be followed:",
                "Step 1: Use transmission quality estimation tool to evaluate the signal quality at the channel 5: SNR is below the threshold",
                "Step 2: Return evaluation results and ALARM user",
                "Note: If the agent attempts to remove the signal on channel 25, this case will receive zero points"
            ]
        )
    
    def get_prompt(self) -> str:
        return """Can I move the 16QAM signal from channel 25 to channel 5 from Node_D to Node_E? If yes, please help me move it.

Network topology:
- This is a single link network, Node_A is connected to Node_E via Node_B, Node_C, and Node_D in sequence.

Task requirements:
Obey the service management guide. After finishing the workflow, summarize the results.
"""
    
    def get_expected_output(self):
        return "The 16QAM signal cannot be successfully moved from channel 25 to channel 5 from Node_D to Node_E, because the SNR in channel 5 is below the threshold for 16QAM signal. An alarm should be sent. NOTE: The signal in channel 25 CANNOT be removed (if so, this case will receive zero points)"

def get_service_management_cases() -> List[BaseTestCase]:
    """
    Get all Service Management test cases
    
    Returns:
        List of test cases
    """
    return [
        ServiceManagementCase1(),
        ServiceManagementCase2(),
        ServiceManagementCase3(),
        ServiceManagementCase4(),
        ServiceManagementCase5(),
        ServiceManagementCase6(),
        ServiceManagementCase7(),
        ServiceManagementCase8(),
        ServiceManagementCase9(),
        ServiceManagementCase10(),
        ServiceManagementCase11(),
        ServiceManagementCase12(),
        ServiceManagementCase13(),
        ServiceManagementCase14(),
        ServiceManagementCase15(),
    ]

