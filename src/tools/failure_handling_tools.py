"""
Failure Handling tools
For optical network fault location and diagnosis
"""
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from .base_tool import BaseTool
from .rag_tool import RAGTool


class Query_Rx_Q_factor(BaseTool):
    """
    Query Q-factor tool for querying the average Q-factor of all channels.
    """
    
    def __init__(self):
        super().__init__(
            name="query_rx_q_factor",
            description="Query Q-factor tool for querying the average Q-factor of all channels at the receiver."
        )
    
    def _execute(self, case_id: str, **kwargs) -> Dict[str, Any]:
        """
        Query the average Q-factor of all channels for the given test case.

        Args:
            case_id: The test case ID (e.g., "FH_001")
            **kwargs: Other arguments

        Returns:
            Dict[str, Any]: Q-factor query result
        """
        if case_id == "FH_001":
            q_factor = 7.0
        elif case_id == "FH_002":
            q_factor = 0
        elif case_id == "FH_003":
            q_factor = 6.2
        elif case_id == "FH_004":
            q_factor = 0
        elif case_id == "FH_005":
            q_factor = 0
        else:
            q_factor = None

        return {
            "case_id": case_id,
            "q_factor": q_factor,
            "status": "success"
        }
    
    def to_langchain_tool(self):
        """Convert to LangChain tool"""
        tool_instance = self
        
        @tool
        def query_rx_q_factor(case_id: str, **kwargs) -> Dict[str, Any]:
            """
            Query the average Q-factor of all channels for the given test case.

            Args:
                case_id (str): The test case ID (e.g., "FH_001"), required.

            Returns:
                Dict[str, Any]: Q-factor query result
            """
            return tool_instance._execute(case_id=case_id, **kwargs)
        return query_rx_q_factor

class Query_OA_inout_power(BaseTool):
    """
    Query OA input/output power tool for querying the input and output power of all OAs.
    """
    
    def __init__(self):
        super().__init__(
            name="query_oa_inout_power",
            description="Query tool for getting the input and output power of all OAs. Returns a 2x5 array: [[input_power(OA1)..input_power(OA5)], [output_power(OA1)..output_power(OA5)]] (in dBm)."
        )
    
    def _execute(self, case_id: str, **kwargs) -> Dict[str, Any]:
        """
        Query the input and output power for all OAs for the given test case.

        Args:
            case_id: The test case ID (e.g., "FH_001")
            **kwargs: Other arguments

        Returns:
            Dict[str, Any]: OA input/output power query result
        """
        # Demo/mock data (should eventually come from the real test database)
        if case_id == "FH_001": # OA4 gain degrade
            input_power = [2.3, -5.3, -8.2, -2.6, -16.9]     # Example values for OA1 - OA5 (dBm)
            output_power = [18.8, 19.1, 19.9, 8, -3.8]     # Example values for OA1 - OA5 (dBm)
        elif case_id == "FH_002": # fibercut at Fiber2
            input_power = [2.3, -5.3, -60, -60, -60]     # Example values for OA1 - OA5 (dBm)
            output_power = [18.8, 19.1, -60, -60, -60] 
        elif case_id == "FH_003": # Fiber3 4 dB att
            input_power = [2.3, -5.3, -8.2, -6.1, -9.5]     # Example values for OA1 - OA5 (dBm)
            output_power = [18.8, 19.1, 19.9, 15.5, 3.7] 
        elif case_id == "FH_004": # OA2 failure
            input_power = [2.3, -5.3, -60, -60, -60]     # Example values for OA1 - OA5 (dBm)
            output_power = [18.8, -60, -60, -60, -60] 
        elif case_id == "FH_005": # Rx failure
            input_power = [2.3, -5.3, -8.2, -2.6, -6.9]     # Example values for OA1 - OA5 (dBm)
            output_power = [18.8, 19.1, 19.9, 19, 6.3] 
        else:
            input_power = [None] * 5
            output_power = [None] * 5

        return {
            "case_id": case_id,
            "oa_inout_power": [input_power, output_power],
            "status": "success"
        }

    def to_langchain_tool(self):
        """Transfer to Langchain tool"""
        tool_instance = self

        @tool
        def query_oa_inout_power(case_id: str, **kwargs) -> Dict[str, Any]:
            """
            Query the input and output power of all OAs for the given test case.

            Args:
                case_id (str): The test case ID (e.g., "FH_001"), required.

            Returns:
                Dict[str, Any]: OA input/output power query result. The key "oa_inout_power" is a [2,5] array:
                    [
                        [input_power(OA1),input_power(OA2),...,input_power(OA5)],
                        [output_power(OA1),output_power(OA2),...,output_power(OA5)]
                    ]
            """
            return tool_instance._execute(case_id=case_id, **kwargs)

        return query_oa_inout_power 

class Query_Standard_Parameters(BaseTool):
    """
    Tool to query the standard attenuation and gain values for optical amplifiers (OAs) and fibers
    in the optical network failure handling workflow.
    """
    def __init__(self):
        super().__init__(
            name="query_standard_parameters",
            description=
        "Return the standard attenuation values of all fibers (Fiber1 to Fiber4) and the standard gain values of all OAs (OA1 to OA5), as required for failure analysis.")


    def _execute(self, **kwargs) -> Dict[str, Any]:
        """
        Execute the query to retrieve the standard values.

        Returns:
            Dict[str, Any]: Contains standard attenuation (dB) for fibers and standard gain (dB) for OAs.
        """
        return {
            "standard_fiber_attenuations": {
                "Fiber1": 24.0,
                "Fiber2": 27.0,
                "Fiber3": 22.0,
                "Fiber4": 25.0,
            },
            "standard_oa_gains": {
                "OA1": 16.5,
                "OA2": 24.4,
                "OA3": 28.1,
                "OA4": 21.6,
                "OA5": 13.2,
            },
            "status": "success"
        }

    def to_langchain_tool(self):
        """Transfer to Langchain tool for integration"""
        tool_instance = self

        @tool
        def query_standard_parameters(**kwargs) -> Dict[str, Any]:
            """
            Query the standard values for all OA gains and fiber attenuations.

            Returns:
                Dict[str, Any]: {
                    'standard_fiber_attenuations': {'Fiber1': 24.0, ...},
                    'standard_oa_gains': {'OA1': 16.5, ...},
                    'status': 'success'
                }
            """
            return tool_instance._execute(**kwargs)

        return query_standard_parameters


def get_failure_handling_tools(rag_directory: str = "./docs") -> List[BaseTool]:
    """
    Get all tools related to Failure Handling
    
    Args:
        rag_directory: RAG document directory path
        
    Returns:
        Tool list
    """
    return [
        Query_Rx_Q_factor(),
        Query_OA_inout_power(),
        Query_Standard_Parameters(),
        RAGTool(rag_directory=rag_directory),
    ]

