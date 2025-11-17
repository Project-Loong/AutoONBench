"""
Service Management tools
For establishing and terminating optical network services.
"""
from re import I
from typing import List, Dict, Any
from langchain_core.tools import tool
from .base_tool import BaseTool
from .rag_tool import RAGTool


class TransmissionQualityEstimator(BaseTool):
    """
    QoT tool for estimating the transmission quality of optical signals on a specified path.
    """
    
    def __init__(self):
        super().__init__(
            name="transmission_quality_estimator",
            description="QoT tool for estimating the transmission quality of optical signals on a specified path."
        )
    
    def _execute(self, source: str, destination: str, channel: int, mod_format: str, **kwargs) -> Dict[str, Any]:
        """
        Estimate the transmission quality of optical signals on a specified path.

        Args:
            source: Source node name. e.g. Node_A, Node_B.
            destination: Destination node name. e.g. Node_A, Node_B.
            channel: Channel number.
            mod_format: Modulation format. e.g. QPSK, 16QAM.
            **kwargs: Other parameters.

        Returns:
            Dictionary containing transmission quality metric: SNR (dB).
        """
        # Fake data
        # In the order of Node_A ~ Node_E, the farther the distance, the smaller the Q-factor.
        node_order = ['Node_A', 'Node_B', 'Node_C', 'Node_D', 'Node_E']
        channel_list = [5, 10, 15, 20, 25]
        # SNR lookup table for any two node pairs
        _snr_table = {}
        snr_matrix = [
            [16.0, 14.6, 12.8, 9.4, 8.2],   # Node_A-Node_*
            [14.6, 16.0, 14.2, 11.6, 8.5],   # Node_B-Node_*
            [12.8, 14.2, 16.0, 12.3, 11.1],  # Node_C-Node_*
            [9.4,  11.6, 12.3, 16.0, 12.76],  # Node_D-Node_*
            [8.2,  8.5,  11.1, 12.76, 16.0],  # Node_E-Node_*
        ]
        # Set SNR for each channel
        for i, src in enumerate(node_order):
            for j, dst in enumerate(node_order):
                snrbase = snr_matrix[i][j]
                ch_dict = {}
                for ch_idx, ch in enumerate(channel_list):
                    ch_dict[ch] = snrbase + 0.02 * ch_idx
                _snr_table[(src, dst)] = ch_dict
        
        key = (source, destination)
        if key in _snr_table and channel in _snr_table[key]:
            snr = _snr_table[key][channel]
        else:
            raise ValueError(f"Unknown path or channel: {key} {channel}")

        if mod_format.upper() == "QPSK":
            pass
        elif mod_format.upper() == "16QAM":
            snr = snr - 0.3
        else:
            raise ValueError(f"Unknown modulation format: {mod_format.upper()}")

        return {
            "source": source,
            "destination": destination,
            "channel": channel,
            "mod_format": mod_format,
            "SNR": snr
        }


    def to_langchain_tool(self):
        """Convert to LangChain tool"""
        tool_instance = self
        
        @tool
        def transmission_quality_estimator(source: str, destination: str, channel: int, mod_format: str) -> Dict[str, Any]:
            """Estimate the transmission quality of optical signals on a specified path. Return quality metric including SNR.

            Args:
                source (str): Source node name. e.g. Node_A, Node_B.
                destination (str): Destination node name. e.g. Node_A, Node_B.
                channel (int): Channel number.
                mod_format (str): Modulation format. e.g. QPSK, 16QAM.

            Returns:
                Dict[str, Any]: Dictionary containing transmission quality metric: SNR (dB).
            """
            return tool_instance._execute(source=source, destination=destination, channel=channel, mod_format=mod_format)
        
        return transmission_quality_estimator


class TransceiverController(BaseTool):
    """
    Transceiver controller tool for controlling the transceiver, 
    including adding/removing wavelengths, launch power adjustment, etc.
    """
    
    def __init__(self):
        super().__init__(
            name="transceiver_controller",
            description="Transceiver controller tool for controlling the transceiver, including adding/removing wavelengths, launch power adjustment, etc."
        )
    
    def _execute(self, source: str, destination: str, action: str, channel: int, mod_format: str, **kwargs) -> Dict[str, Any]:
        """
        Control the transceiver, including adding/removing wavelengths, launch power adjustment, etc.
        
        Args:
            source (str): Source node name. e.g. "Node_A".
            destination (str): Destination node name. e.g. "Node_B".
            action (str): Action type. One of the following: "add_channel", "remove_channel", "power_optimization".
            channel (int): Channel index.
            mod_format (str): Modulation format. One of the following: "QPSK", "16QAM".

        Returns:
            Dictionary containing operation result, including status and configuration details.
        """
        node_pair = (source, destination)
        channel_list = [5, 10, 15, 20, 25]
        if action == "add_channel":
            return {
                "source": source,
                "destination": destination,
                "action": action,
                "channel": channel,
                "mod_format": mod_format,
                "status": "success"
            }
        elif action == "remove_channel":
            if channel not in channel_list:
                raise ValueError(f"Invalid channel: {channel}")
            return {
                "source": source,
                "destination": destination,
                "action": action,
                "channel": channel,
                "mod_format": mod_format,
                "status": "success"
            }
        elif action == "power_optimization":
            return {
                "source": source,
                "destination": destination,
                "action": action,
                "channel": channel,
                "mod_format": mod_format,
                "status": "success"
            }
        else:
            raise ValueError(f"Unknown action: {action}")
    
    def to_langchain_tool(self):
        """转换为LangChain工具"""
        tool_instance = self
        
        @tool
        def transceiver_controller(source: str, destination: str, action: str, channel: int, mod_format: str) -> Dict[str, Any]:
            """Control optical transceivers, including adding/removing wavelengths, power adjustment, etc.

            Args:
                source (str): Source node name. e.g. "Node_A".
                destination (str): Destination node name. e.g. "Node_B".
                action (str): Action type. One of the following: "add_channel", "remove_channel", "power_optimization".
                channel (int): Channel number.
                mod_format (str): Modulation format. One of the following: "QPSK", "16QAM".

            Returns:
                Dict[str, Any]: Dictionary containing operation result, including status and configuration details.
            """
            return tool_instance._execute(source=source, destination=destination, action=action, channel=channel, mod_format=mod_format)
        
        return transceiver_controller


class QueryQfactor(BaseTool):
    """
    Query Q-factor tool for querying the Q-factor of a given channel.
    """

    def __init__(self):
        super().__init__(
            name="query_qfactor",
            description="Query Q-factor tool for querying the Q-factor of a given channel."
        )

    def _execute(self, channel: int, **kwargs) -> Dict[str, Any]:
        """
        Query the Q-factor of a given channel.

        Args:
            channel: Channel index.

        Returns:
            Dictionary containing the Q-factor value.
        """
        # Fake data
        channel_list = [5, 10, 15, 20, 25]
        q_factor_list = [6.2, 6.5, 7.1, 7.5, 8.0]
        if channel in channel_list:
            q_factor = q_factor_list[channel_list.index(channel)]
        else:
            raise ValueError(f"Unknown channel: {channel}")
        return {
            "channel": channel,
            "q_factor": q_factor,
            "status": "success"
        }

    def to_langchain_tool(self):
        """转换为LangChain工具"""
        tool_instance = self

        @tool
        def query_qfactor(channel: int) -> Dict[str, Any]:
            """Query the Q-factor of a given channel.

            Args:
                channel (int): Channel number to query.

            Returns:
                Dict[str, Any]: Dictionary containing the q_factor of the channel.
            """
            return tool_instance._execute(channel=channel)

        return query_qfactor


class AlarmUser(BaseTool):
    """
    Tool for sending a user alarm/notification message.
    """
    def __init__(self):
        super().__init__(
            name="alarm_user",
            description="Send an alarm (warning) message to the user. Input is the content to notify."
        )

    def _execute(self, message: str, **kwargs) -> Dict[str, Any]:
        """
        Echoes the warning message to the user.

        Args:
            message: Warning content to notify the user.

        Returns:
            Dictionary containing the echoed message.
        """
        return {
            "alert": message,
            "status": "notified"
        }
    
    def to_langchain_tool(self):
        """Convert to LangChain tool"""
        tool_instance = self

        @tool
        def alarm_user(message: str) -> Dict[str, Any]:
            """Send a user alarm/notification message.

            Args:
                message (str): The warning message content.

            Returns:
                Dict[str, Any]: Echoed message content with notification status.
            """
            return tool_instance._execute(message=message)

        return alarm_user


def get_service_management_tools(rag_directory: str = "./docs") -> List[BaseTool]:
    """
    get all tools for service management
    
    Args:
        rag_directory: RAG document directory path
        
    Returns:
        List of tools
    """
    return [
        TransmissionQualityEstimator(),
        TransceiverController(),
        QueryQfactor(),
        AlarmUser(),
        RAGTool(rag_directory=rag_directory),
    ]

