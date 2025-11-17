"""
Network Maintenance工具接口
用于光网络运维任务，如光纤割接、光放大器更换等
"""
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from .base_tool import BaseTool
from .rag_tool import RAGTool


class Notification(BaseTool):
    """
    Notify the OTN sites that will be affected by the fiber cutover.
    """
    
    def __init__(self):
        super().__init__(
            name="notification_tool",
            description="Notifies all OTN sites that will be affected by a fiber cutover. Specify the fiber_id and action type (such as 'pre_notification' or 'post_notification') to assist with pre- and post-cutover communication, clearly identifying the affected sites and fiber details.",
        )
    
    def _execute(self, OTN_sites: str, fiber_id: str, **kwargs) -> Dict[str, Any]:
        """
        Notifies all OTN sites that will be affected by a fiber cutover.

        Args:
            OTN_sites (str): Names of the OTN (Optical Transport Network) sites to be notified (e.g., "SH_Tx", "HZ_RX", "NJ_RX").
            fiber_id (str): The fiber undergoing cutover. (e.g. "Fiber1")
            **kwargs: Other optional parameters, such as action type (e.g., "pre_notification", "post_notification") or additional information to include in the notification.

        Returns:
            Dict[str, Any]: Feedback or confirmation from the notified OTN sites.
        """
        
        return f"The OTN sites {OTN_sites} are ready for the following cutover."


    def to_langchain_tool(self):
        """转换为LangChain工具"""
        tool_instance = self
        
        @tool
        def notification_tool(OTN_sites: str, fiber_id: str) -> Dict[str, Any]:
            """
            Notifies OTN (Optical Transport Network) sites about an upcoming fiber cutover task. Specify the affected sites, the fiber ID, and the action type (such as "pre_notification" or "post_notification"), in accordance with the Network Maintenance workflow.

            Args:
                OTN_sites (str): Comma-separated names of the OTN sites to notify (e.g., "SH_Tx,HZ_Rx,NJ_Rx").
                fiber_id (str): The fiber undergoing cutover (e.g., "Fiber1").

            Returns:
                Dict[str, Any]: Confirmation of which OTN sites were notified and about which fiber and action.
            """
            return tool_instance._execute(OTN_sites=OTN_sites, fiber_id=fiber_id)
        
        return notification_tool

class Attenuation_Query_Tool(BaseTool):
    """
    Query the attenuation of a specified fiber.
    """
    
    def __init__(self):
        super().__init__(
            name="attenuation_query_tool",
            description="Query the attenuation of a specified fiber"
        )
    
    def _execute(self, fiber_id: str, status: str, **kwargs) -> Dict[str, Any]:
        """
        Query the attenuation value of the specified fiber before or after a cutover operation.

        Args:
            fiber_id (str): The ID of the fiber undergoing cutover (e.g., "Fiber1").
            status (str): Timing of query, "Before" or "After" the cutover. (e.g., "Before" or "After")
            **kwargs: Other optional parameters.

        Returns:
            Dict[str, Any]: Dictionary with fiber_id, query status, and the attenuation value (in dB).
        """

        mock_attenuation_values = {
            "Fiber1": {"Before": 18.2, "After": 19.5},
            "Fiber2": {"Before": 13, "After": 17.2},
            "Fiber3": {"Before": 18.1, "After": 22},
            "Fiber4": {"Before": 18.9, "After": 19},
            "Fiber5": {"Before": 18.5, "After": 22},
            "Fiber6": {"Before": 16, "After": 19.9},
            "Fiber7": {"Before": 19, "After": 19.9},
        }
        att_data = mock_attenuation_values.get(fiber_id, {})
        attenuation = att_data.get(status, None)

        return {
            "fiber_id": fiber_id,
            "status": status,
            "attenuation": attenuation,
            "unit": "dB",
        }
        
    
    def to_langchain_tool(self):
        """Transfer to langchain tool"""
        tool_instance = self
        
        @tool
        def attenuation_query_tool(fiber_id: str, status: str, **kwargs) -> Dict[str, Any]:
            """
            Query the attenuation value of the specified fiber before or after a cutover operation.

            Args:
                fiber_id (str): The ID of the fiber undergoing cutover (e.g., "Fiber1").
                status (str): Timing of query, "Before" or "After" the cutover. (e.g., "Before" or "After")
                **kwargs: Other optional parameters.

            Returns:
                Dict[str, Any]: Dictionary with fiber_id, query status, and the attenuation value (in dB).
            """
            return tool_instance._execute(fiber_id=fiber_id, status=status, **kwargs)
        
        return attenuation_query_tool


import time
class Communicate_Engineer_Tool(BaseTool):
    def __init__(self):
        super().__init__(
            name="communicate_engineer_tool",
            description="Notify the engineer to begin fiber cutover and wait for its completion. Input: fiber_id. Output: confirmation that cutover has been completed."
        )

    def _execute(self, fiber_id: str, **kwargs) -> Dict[str, Any]:
        """
        Notify the engineer that the specified fiber can begin cutover, wait for cutover to complete.

        Args:
            fiber_id (str): The ID of the fiber to be cut over. (e.g. "Fiber1")

        Returns:
            Dict[str, Any]: Returns the cutover result.
        """

        time.sleep(2)
        return {
            "fiber_id": fiber_id,
            "message": "Cutover has been completed."
        }

    def to_langchain_tool(self):
        """Transfer to langchain tool"""
        tool_instance = self

        @tool
        def communicate_engineer_tool(fiber_id: str, **kwargs) -> Dict[str, Any]:
            """
            Notify the engineer that the specified fiber can begin cutover.

            Args:
                fiber_id (str): The ID of the fiber to be cut over. (e.g. "Fiber1")

            Returns:
                Dict[str, Any]: Cutover completion confirmation.
            """
            return tool_instance._execute(fiber_id=fiber_id, **kwargs)

        return communicate_engineer_tool

class Query_Q_Factor_Tool(BaseTool):
    def __init__(self):
        super().__init__(
            name="query_q_factor_tool",
            description="Query the Q-factor of the specified OTN site. Input: site_name (e.g., HZ_Rx or NJ_Rx). Output: Q-factor in dB."
        )

    def _execute(self, site_name: str, **kwargs) -> Dict[str, Any]:
        """
        Query the Q-factor of the specified OTN site.

        Args:
            site_name (str): Name of the OTN site ("HZ_Rx" or "NJ_Rx")

        Returns:
            Dict[str, Any]: Q-factor value in dB
        """
        if site_name == "HZ_Rx":
            q_factor = 11
        elif site_name == "NJ_Rx":
            q_factor = 8
        else:
            q_factor = None

        if q_factor is not None:
            return {
                "site_name": site_name,
                "q_factor_db": q_factor,
                "message": f"Q-factor at {site_name} is {q_factor} dB."
            }
        else:
            return {
                "site_name": site_name,
                "error": "Unknown site name. Please specify 'HZ_Rx' or 'NJ_Rx'."
            }

    def to_langchain_tool(self):
        """Transfer to langchain tool"""
        tool_instance = self

        @tool
        def query_q_factor_tool(site_name: str, **kwargs) -> Dict[str, Any]:
            """
            Query the Q-factor of the specified OTN site.

            Args:
                site_name (str): Name of the OTN site ("HZ_Rx" or "NJ_Rx")

            Returns:
                Dict[str, Any]: Q-factor value in dB
            """
            return tool_instance._execute(site_name=site_name, **kwargs)

        return query_q_factor_tool

def get_network_maintenance_tools(rag_directory: str = "./docs") -> List[BaseTool]:
    """
    获取Network Maintenance相关的所有工具
    
    Args:
        rag_directory: RAG文档目录路径
        
    Returns:
        工具列表
    """
    return [
        Notification(),
        Attenuation_Query_Tool(),
        Communicate_Engineer_Tool(),
        Query_Q_Factor_Tool(),
        RAGTool(rag_directory=rag_directory),
    ]

