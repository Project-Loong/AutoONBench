"""
Agent factory - for creating different types of ReAct Agents
"""
from typing import List, Optional
from langchain_core.language_models import BaseChatModel
from langgraph.prebuilt import create_react_agent

from ..tools.base_tool import BaseTool


class AgentFactory:
    """
    Agent factory class
    
    For creating different types of ReAct Agents, each Agent corresponds to a task type
    """
    
    @staticmethod
    def create_service_management_agent(
        model: BaseChatModel,
        tools: List[BaseTool],
        state_modifier: Optional[str] = None,
        debug: bool = False
    ):
        """
        Create Service Management Agent
        
        Args:
            model: Language model
            tools: Tool list
            state_modifier: Agent state modifier (system prompt)
            debug: Whether to enable debug mode
            
        Returns:
            ReAct Agent
        """
        langchain_tools = [tool.to_langchain_tool() for tool in tools]
        
        default_modifier = (
            "You are an expert of optical network service management. "
            "You are responsible for establishing and terminating optical network services. "
            "You need to follow the given workflow and call appropriate tools to complete tasks "
            "such as adding or removing wavelengths between nodes."
        )
        
        return create_react_agent(
            model,
            langchain_tools,
            state_modifier=state_modifier or default_modifier,
            debug=debug
        )
    
    @staticmethod
    def create_network_maintenance_agent(
        model: BaseChatModel,
        tools: List[BaseTool],
        state_modifier: Optional[str] = None,
        debug: bool = False
    ):
        """
        Create Network Maintenance Agent
        
        Args:
            model: Language model
            tools: Tool list
            state_modifier: Agent state modifier (system prompt)
            debug: Whether to enable debug mode
            
        Returns:
            ReAct Agent
        """
        langchain_tools = [tool.to_langchain_tool() for tool in tools]
        
        default_modifier = (
            "You are an expert of optical network maintenance. You are responsible for assisting humans in completing maintenance tasks such as fiber cutover restoration. You need to follow the given workflow and call appropriate tools to complete maintenance tasks."
        )
        
        return create_react_agent(
            model,
            langchain_tools,
            state_modifier=state_modifier or default_modifier,
            debug=debug
        )
    
    @staticmethod
    def create_failure_handling_agent(
        model: BaseChatModel,
        tools: List[BaseTool],
        state_modifier: Optional[str] = None,
        debug: bool = False
    ):
        """
        Create Failure Handling Agent
        
        Args:
            model: Language model
            tools: Tool list
            state_modifier: Agent state modifier (system prompt)
            debug: Whether to enable debug mode
            
        Returns:
            ReAct Agent
        """
        langchain_tools = [tool.to_langchain_tool() for tool in tools]
        
        default_modifier = (
            "You are an expert of optical network failure handling. You are responsible for identifying and localizing failures in optical networks. You need to follow the given workflow and call appropriate tools to complete failure handling tasks such as identifying and localizing the soft failures and hard failures."
        )
        
        return create_react_agent(
            model,
            langchain_tools,
            state_modifier=state_modifier or default_modifier,
            debug=debug
        )
    
    @staticmethod
    def create_network_optimization_agent(
        model: BaseChatModel,
        tools: List[BaseTool],
        state_modifier: Optional[str] = None,
        debug: bool = False
    ):
        """
        Create Network Optimization Agent   
        
        Args:
            model: Language model
            tools: Tool list
            state_modifier: Agent state modifier (system prompt)
            debug: Whether to enable debug mode
            
        Returns:
            ReAct Agent
        """
        langchain_tools = [tool.to_langchain_tool() for tool in tools]
        
        default_modifier = (
            "You are an expert of optical network optimization. "
            "You are responsible for adjusting amplifier gains and tilts "
            "to achieve optimal signal performance. "
            "You need to optimize network parameters based on performance requirements."
        )
        
        return create_react_agent(
            model,
            langchain_tools,
            state_modifier=state_modifier or default_modifier,
            debug=debug
        )
    
    @staticmethod
    def create_network_modeling_agent(
        model: BaseChatModel,
        tools: List[BaseTool],
        state_modifier: Optional[str] = None,
        debug: bool = False
    ):
        """
        Create Network Modeling Agent
        
        Args:
            model: Language model
            tools: Tool list
            state_modifier: Agent state modifier (system prompt)
            debug: Whether to enable debug mode
            
        Returns:
            ReAct Agent
        """
        langchain_tools = [tool.to_langchain_tool() for tool in tools]
        
        default_modifier = (
            "You are an expert of optical network modeling. "
            "You can access to a dataset of optical network, containing 13000 samples, but you may not need to use all of them. "
            "You may not need to use all 13000 samples, but you should explore enough data to understand the relationship"
            "The input is a list of EDFA settings, including gains and tilts of 6 EDFAs. "
            "The output is a list of Q-factors of the 5 channels. "
            "You need to model the network based on the dataset. "
            "After you think you are done, you can use the tool to validate the network model. "
            "Just test 10 samples from the test dataset."
        )
        
        return create_react_agent(
            model,
            langchain_tools,
            state_modifier=state_modifier or default_modifier,
            debug=debug
        )


def create_agent(
    agent_type: str,
    model: BaseChatModel,
    tools: List[BaseTool],
    state_modifier: Optional[str] = None,
    debug: bool = False
):
    """
    Convenient function: Create Agent based on type
    
    Args:
        agent_type: Agent type ("service_management", "network_maintenance", 
                   "failure_handling", "network_optimization", "network_modeling")
        model: Language model
        tools: Tool list
        state_modifier: Agent state modifier (system prompt)
        debug: Whether to enable debug mode
        
    Returns:
        ReAct Agent
    """
    factory_methods = {
        "service_management": AgentFactory.create_service_management_agent,
        "network_maintenance": AgentFactory.create_network_maintenance_agent,
        "failure_handling": AgentFactory.create_failure_handling_agent,
        "network_optimization": AgentFactory.create_network_optimization_agent,
        "network_modeling": AgentFactory.create_network_modeling_agent,
    }
    
    if agent_type not in factory_methods:
        raise ValueError(f"Unknown agent type: {agent_type}")
    
    return factory_methods[agent_type](model, tools, state_modifier, debug)

