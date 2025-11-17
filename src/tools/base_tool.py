"""
Tools base class - all tools should inherit this class
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from langchain_core.tools import BaseTool as LangChainBaseTool


class BaseTool(ABC):
    """
    Tools base class
    
    All optical network maintenance tools should inherit this class and implement the necessary methods.
    The tool finally needs to be converted to a LangChain compatible tool object.
    """
    
    def __init__(self, name: str, description: str):
        """
        Initialize tool
        
        Args:
            name: Tool name
            description: Tool description
        """
        self.name = name
        self.description = description
        self._langchain_tool: Optional[LangChainBaseTool] = None
    
    @abstractmethod
    def _execute(self, **kwargs) -> Any:
        """
        Execute the core logic of the tool
        
        Args:
            **kwargs: Tool parameters
            
        Returns:
            Tool execution result
        """
        pass
    
    @abstractmethod
    def to_langchain_tool(self) -> LangChainBaseTool:
        """
        Convert tool to LangChain compatible tool object
        
        Returns:
            LangChain tool object
        """
        pass
    
    def get_schema(self) -> Dict[str, Any]:
        """
        Get the input parameter schema of the tool
        
        Returns:
            Parameter schema dictionary
        """
        return {}

