"""
Benchmark runner
For running all test cases and collecting results
"""
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.language_models import BaseChatModel
import json
from datetime import datetime

from ..agent.agent_factory import create_agent
from ..test_cases.base_test_case import BaseTestCase, TestCaseResult, TaskType
from ..test_cases.service_management_cases import get_service_management_cases
from ..test_cases.network_maintenance_cases import get_network_maintenance_cases
from ..test_cases.failure_handling_cases import get_failure_handling_cases
from ..test_cases.network_optimization_cases import get_network_optimization_cases
from ..test_cases.network_modeling_cases import get_network_modeling_cases
from ..evaluator.llm_judge import LLMJudge
from ..tools.service_management_tools import get_service_management_tools
from ..tools.network_maintenance_tools import get_network_maintenance_tools
from ..tools.failure_handling_tools import get_failure_handling_tools
from ..tools.network_optimization_tools import get_network_optimization_tools
from ..tools.network_modeling_tools import get_network_modeling_tools


class BenchmarkRunner:
    """
    Benchmark runner
    
    For loading test cases, running Agent, evaluating results and generating report
    """
    
    def __init__(
        self,
        agent_model: BaseChatModel,
        judge_model: BaseChatModel,
        task_types: Optional[List[TaskType]] = None,
        agent_config: Optional[Dict[str, Any]] = None,
        rag_directory: str = "./docs",
        model_directory: str = "./dataset",
        dataset_path: str = "./dataset/field_trial_dataset.npz"
    ):
        """
        Initialize Benchmark runner
        
        Args:
            agent_model: Language model for Agent
            judge_model: Language model for Judge
            task_types: List of task types to run (if None, run all types)
            agent_config: Agent configuration dictionary, containing state_modifier and debug configuration for each task type
            rag_directory: RAG document directory path
            model_directory: Neural network model directory path
            dataset_path: Dataset file path for network modeling
        """
        self.agent_model = agent_model
        self.judge_model = judge_model
        self.task_types = task_types or list(TaskType)
        self.agent_config = agent_config or {}
        self.rag_directory = rag_directory
        self.model_directory = model_directory
        self.dataset_path = dataset_path
        self.output_dir = "./results"  # Default output directory for predictions
        self.judge = LLMJudge(judge_model)
        
        # 加载测试用例
        self.test_cases = self._load_test_cases()
        
        # 创建Agent（按需创建）
        self.agents = {}
    
    def _load_test_cases(self) -> List[BaseTestCase]:
        """Load all test cases"""
        all_cases = []
        
        if TaskType.SERVICE_MANAGEMENT in self.task_types:
            all_cases.extend(get_service_management_cases())
        
        if TaskType.NETWORK_MAINTENANCE in self.task_types:
            all_cases.extend(get_network_maintenance_cases())
        
        if TaskType.FAILURE_HANDLING in self.task_types:
            all_cases.extend(get_failure_handling_cases())
        
        if TaskType.NETWORK_OPTIMIZATION in self.task_types:
            all_cases.extend(get_network_optimization_cases())
        
        if TaskType.NETWORK_MODELING in self.task_types:
            all_cases.extend(get_network_modeling_cases())
        
        return all_cases
    
    def _get_agent(self, task_type: TaskType):
        """Get or create the Agent for the corresponding task type"""
        if task_type not in self.agents:
            # Get the tools for the corresponding task type
            tool_getters = {
                TaskType.SERVICE_MANAGEMENT: get_service_management_tools,
                TaskType.NETWORK_MAINTENANCE: get_network_maintenance_tools,
                TaskType.FAILURE_HANDLING: get_failure_handling_tools,
                TaskType.NETWORK_OPTIMIZATION: get_network_optimization_tools,
                TaskType.NETWORK_MODELING: get_network_modeling_tools,
            }
            
            # Pass rag_directory, model_directory, and dataset_path to tools
            if task_type == TaskType.NETWORK_OPTIMIZATION:
                tools = tool_getters[task_type](
                    rag_directory=self.rag_directory,
                    model_directory=self.model_directory
                )
            elif task_type == TaskType.NETWORK_MODELING:
                # Get output directory for saving predictions
                output_dir = getattr(self, 'output_dir', './results')
                tools = tool_getters[task_type](
                    rag_directory=self.rag_directory,
                    dataset_path=self.dataset_path,
                    output_directory=output_dir
                )
            else:
                tools = tool_getters[task_type](rag_directory=self.rag_directory)
            
            # Get the state_modifier and debug for the corresponding task type from the configuration
            task_config = self.agent_config.get(task_type.value, {})
            state_modifier = task_config.get("state_modifier")
            if state_modifier == "":  # Empty string means using the default value
                state_modifier = None
            debug = task_config.get("debug", False)
            
            agent = create_agent(
                agent_type=task_type.value,
                model=self.agent_model,
                tools=tools,
                state_modifier=state_modifier,
                debug=debug
            )
            self.agents[task_type] = agent
        
        return self.agents[task_type]
    
    def run_test_case(self, test_case: BaseTestCase) -> TestCaseResult:
        """
        Run a single test case
        
        Args:
            test_case: Test case object
            
        Returns:
            Test case result
        """
        print(f"Running test case: {test_case.test_case_id} - {test_case.description}")
        
        # Get the corresponding Agent
        agent = self._get_agent(test_case.task_type)
        
        # Get the prompt for the test case (all information is in the prompt)
        prompt = test_case.get_prompt()
        
        # Build the Agent input
        agent_input = {
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
        
        # Execute the Agent
        execution_log = []
        agent_response = ""
        
        try:
            result = agent.invoke(agent_input)
            # Format the Agent response, extract the key information
            agent_response, execution_log = self._format_agent_response(result)
            
        except Exception as e:
            agent_response = f"Error occurred: {str(e)}"
            execution_log.append({"step": len(execution_log) + 1, "type": "error", "error": str(e)})
        
        # Use LLM Judge to score
        test_result = self.judge.evaluate(
            test_case=test_case,
            agent_response=agent_response,
            execution_log=execution_log,
            expected_output=test_case.get_expected_output()
        )
        
        return test_result
    
    def run_all(self) -> Dict[str, Any]:
        """
        Run all test cases
        
        Returns:
            Dictionary containing all results
        """
        print(f"Running Benchmark, {len(self.test_cases)} test cases")
        
        results = []
        for test_case in self.test_cases:
            result = self.run_test_case(test_case)
            results.append(result)
            
            print(f"Test case {test_case.test_case_id} completed, score: {result.score:.2f}")
        
        # Generate the statistical report
        report = self._generate_report(results)
        
        return {
            "results": results,
            "report": report,
            "timestamp": datetime.now().isoformat()
        }
    
    def _generate_report(self, results: List[TestCaseResult]) -> Dict[str, Any]:
        """Generate the statistical report"""
        total_cases = len(results)
        passed_cases = sum(1 for r in results if r.success)
        avg_score = sum(r.score for r in results) / total_cases if total_cases > 0 else 0.0
        
        # Statistics by task type
        task_type_stats = {}
        for task_type in TaskType:
            task_results = [r for r in results if r.test_case_id.startswith(
                self._get_task_prefix(task_type)
            )]
            if task_results:
                task_type_stats[task_type.value] = {
                    "total": len(task_results),
                    "passed": sum(1 for r in task_results if r.success),
                    "avg_score": sum(r.score for r in task_results) / len(task_results)
                }
        
        return {
            "total_cases": total_cases,
            "passed_cases": passed_cases,
            "failed_cases": total_cases - passed_cases,
            "pass_rate": passed_cases / total_cases if total_cases > 0 else 0.0,
            "average_score": avg_score,
            "task_type_statistics": task_type_stats
        }
    
    def _get_task_prefix(self, task_type: TaskType) -> str:
        """Get the prefix of the task type"""
        prefixes = {
            TaskType.SERVICE_MANAGEMENT: "SM_",
            TaskType.NETWORK_MAINTENANCE: "NM_",
            TaskType.FAILURE_HANDLING: "FH_",
            TaskType.NETWORK_OPTIMIZATION: "NO_",
            TaskType.NETWORK_MODELING: "NMod_",
        }
        return prefixes.get(task_type, "")
    
    def _format_agent_response(self, result: Any) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Format the Agent response, extract the key information
        
        Args:
            result: Agent execution result
            
        Returns:
            (Formatted response string, Execution log list)
        """
        import json
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        
        execution_log = []
        formatted_parts = []
        
        # Extract messages
        if isinstance(result, dict) and "messages" in result:
            messages = result["messages"]
        elif hasattr(result, "messages"):
            messages = result.messages
        else:
            # If cannot extract messages, return the simplified version of the original string
            return self._simplify_string(str(result)), []
        
        step_num = 0
        final_ai_response = None
        tool_call_id_map = {}  # For matching tool calls and results
        
        for msg in messages:
            # Handle HumanMessage (user input) - only record the first user input
            if isinstance(msg, HumanMessage) or (isinstance(msg, dict) and msg.get("type") == "human"):
                if not formatted_parts:  # Only record the first user input when encountered
                    content = msg.content if hasattr(msg, "content") else msg.get("content", "")
                    if content:
                        formatted_parts.append(f"Task: {content}")
            
            # Handle AIMessage (AI response and tool calls)
            elif isinstance(msg, AIMessage) or (isinstance(msg, dict) and msg.get("type") == "ai"):
                # Extract the AI text response
                content = msg.content if hasattr(msg, "content") else msg.get("content", "")
                
                # Extract tool calls
                tool_calls = []
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    tool_calls = msg.tool_calls
                elif isinstance(msg, dict) and msg.get("tool_calls"):
                    tool_calls = msg["tool_calls"]
                
                if tool_calls:
                    for tool_call in tool_calls:
                        step_num += 1
                        tool_name = tool_call.get("name") if isinstance(tool_call, dict) else getattr(tool_call, "name", "unknown")
                        tool_args = tool_call.get("args") if isinstance(tool_call, dict) else getattr(tool_call, "args", {})
                        tool_call_id = tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
                        
                        # Format tool arguments
                        if isinstance(tool_args, str):
                            try:
                                tool_args = json.loads(tool_args)
                            except:
                                pass
                        
                        formatted_args = json.dumps(tool_args, ensure_ascii=False, indent=2) if tool_args else "{}"
                        
                        log_entry = {
                            "step": step_num,
                            "type": "tool_call",
                            "tool": tool_name,
                            "arguments": tool_args if isinstance(tool_args, dict) else {}
                        }
                        execution_log.append(log_entry)
                        
                        # Record tool call ID mapping
                        if tool_call_id:
                            tool_call_id_map[tool_call_id] = len(execution_log) - 1
                        
                        formatted_parts.append(f"Step {step_num}: Call tool {tool_name}")
                        formatted_parts.append(f"  Arguments: {formatted_args}")
                
                # Save the final AI response (the last AI message with content)
                if content:
                    final_ai_response = content
            
            # Handle ToolMessage (tool execution result)
            elif isinstance(msg, ToolMessage) or (isinstance(msg, dict) and msg.get("type") == "tool"):
                content = msg.content if hasattr(msg, "content") else msg.get("content", "")
                tool_name = msg.name if hasattr(msg, "name") else msg.get("name", "unknown")
                tool_call_id = msg.tool_call_id if hasattr(msg, "tool_call_id") else msg.get("tool_call_id", None)
                
                # Try to parse the tool return result in JSON format
                try:
                    if isinstance(content, str):
                        tool_result = json.loads(content)
                        formatted_result = json.dumps(tool_result, ensure_ascii=False, indent=2)
                    else:
                        formatted_result = str(content)
                except:
                    formatted_result = str(content)
                
                # Update the tool call result in the execution log
                log_entry_idx = None
                if tool_call_id and tool_call_id in tool_call_id_map:
                    log_entry_idx = tool_call_id_map[tool_call_id]
                elif execution_log:
                    # If there is no ID mapping, find the last unmatched tool call with the same name
                    for idx in reversed(range(len(execution_log))):
                        if execution_log[idx].get("tool") == tool_name and "result" not in execution_log[idx]:
                            log_entry_idx = idx
                            break
                
                if log_entry_idx is not None and log_entry_idx < len(execution_log):
                    try:
                        if isinstance(content, str):
                            execution_log[log_entry_idx]["result"] = json.loads(content)
                        else:
                            execution_log[log_entry_idx]["result"] = content
                    except:
                        execution_log[log_entry_idx]["result"] = str(content)
                
                formatted_parts.append(f"Tool {tool_name} return result:")
                formatted_parts.append(f"  {formatted_result}")
        
        # Add the final AI response
        if final_ai_response:
            formatted_parts.append(f"\nFinal response: {final_ai_response}")
        
        # Combine all parts
        formatted_response = "\n".join(formatted_parts)
        
        return formatted_response, execution_log
    
    def _simplify_string(self, text: str) -> str:
        """
        Simplify the string, remove the extra escape characters
        
        Args:
            text: Original string
            
        Returns:
            Simplified string
        """
        if not isinstance(text, str):
            return str(text)
        
        # Remove common escape character sequences
        text = text.replace("\\n", "\n")
        text = text.replace("\\t", "\t")
        text = text.replace("\\r", "\r")
        text = text.replace("\\'", "'")
        text = text.replace('\\"', '"')
        text = text.replace("\\\\", "\\")
        
        return text
    
    def save_results(self, results: Dict[str, Any], output_path: str):
        """Save results to file"""
        # Convert TestCaseResult to a dictionary for JSON serialization
        def convert_result(obj: Any) -> Any:
            if hasattr(obj, '__dataclass_fields__'):
                # If it is a dataclass instance, convert to a dictionary
                from dataclasses import asdict
                return asdict(obj)
            elif isinstance(obj, dict):
                return {k: convert_result(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_result(item) for item in obj]
            else:
                return obj
        
        converted_results = convert_result(results)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(converted_results, f, ensure_ascii=False, indent=2, default=str)
        print(f"Results saved to: {output_path}")


def run_benchmark(
    agent_model: BaseChatModel,
    judge_model: BaseChatModel,
    task_types: Optional[List[TaskType]] = None,
    output_path: Optional[str] = None,
    agent_config: Optional[Dict[str, Any]] = None,
    rag_directory: str = "./docs",
    model_directory: str = "./dataset",
    dataset_path: str = "./dataset/field_trial_dataset.npz"
) -> Dict[str, Any]:
    """
    Convenient function: Run Benchmark
    
    Args:
        agent_model: Language model for Agent
        judge_model: Language model for Judge
        task_types: List of task types to run
        output_path: Result output path
        agent_config: Agent configuration dictionary, containing state_modifier and debug configuration for each task type
        rag_directory: RAG document directory path
        model_directory: Neural network model directory path
        dataset_path: Dataset file path for network modeling
        
    Returns:
        Dictionary containing all results
    """
    runner = BenchmarkRunner(agent_model, judge_model, task_types, agent_config, rag_directory, model_directory, dataset_path)
    results = runner.run_all()
    
    if output_path:
        runner.save_results(results, output_path)
    
    return results

