"""
Base test case class - all test cases should inherit this class and implement the necessary methods.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
from enum import Enum


class TaskType(Enum):
    """Task type enumeration"""
    SERVICE_MANAGEMENT = "service_management"
    NETWORK_MAINTENANCE = "network_maintenance"
    FAILURE_HANDLING = "failure_handling"
    NETWORK_OPTIMIZATION = "network_optimization"
    NETWORK_MODELING = "network_modeling"


@dataclass
class TestCaseResult:
    """Test case execution result"""
    test_case_id: str
    success: bool
    score: float  # 0-100
    execution_log: List[Dict[str, Any]]  # Execution log
    error_message: Optional[str] = None
    agent_response: Optional[str] = None
    evaluation_details: Optional[Dict[str, Any]] = None


class BaseTestCase(ABC):
    """
    Base test case class
    
    All test cases should inherit this class and implement the necessary methods.
    """
    
    def __init__(
        self,
        test_case_id: str,
        task_type: TaskType,
        description: str,
        expected_workflow: Optional[List[str]] = None
    ):
        """
        Initialize test case
        
        Args:
            test_case_id: Test case ID
            task_type: Task type
            description: Test case description
            expected_workflow: Expected workflow (tool call sequence)
        """
        self.test_case_id = test_case_id
        self.task_type = task_type
        self.description = description
        self.expected_workflow = expected_workflow or []
    
    @abstractmethod
    def get_expected_output(self):
        """
        Get the expected output of the test case
        
        Returns:
            Expected output dictionary
        """
        pass
    
    @abstractmethod
    def get_prompt(self) -> str:
        """
        Get the prompt of the test case
        
        Returns:
            Prompt string
        """
        return self.description
    
    def validate_result(self, result: Any, execution_log: List[Dict[str, Any]]) -> bool:
        """
        Validate the test result (basic validation, can be overridden by subclasses)
        
        Args:
            result: Agent execution result
            execution_log: Execution log
            
        Returns:
            Whether the test result is valid
        """
        # TODO: 实现基础验证逻辑
        return True
    
    def get_evaluation_criteria(self) -> Dict[str, Any]:
        """
        Get the evaluation criteria
        
        Returns:
            Evaluation criteria dictionary
        """
        return {
            "correctness": "Agent whether correctly completed the task",
            "workflow_compliance": "Agent whether followed the expected workflow",
            "tool_usage": "Agent whether correctly used the tool",
            "efficiency": "Agent execution efficiency",
        }

