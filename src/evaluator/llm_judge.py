"""
LLM-as-a-judge
"""
import os
import re
import json
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from ..test_cases.base_test_case import BaseTestCase, TestCaseResult, TaskType


class LLMJudge:
    """
    LLM-as-a-judge
    
    Use LLM to score the execution result of the Agent, evaluate its correctness, workflow compliance, etc.
    """
    
    def __init__(self, model: BaseChatModel, judge_prompt: Optional[str] = None):
        """
        Initialize LLM Judge
        
        Args:
            model: Language model for scoring
            judge_prompt: Customized scoring prompt
        """
        self.model = model
        self.judge_prompt = judge_prompt or self._get_default_judge_prompt()
    
    def _get_default_judge_prompt(self) -> str:
        """Get the default scoring prompt"""
        return """You are a professional evaluator, responsible for evaluating the execution result of the optical network operation and maintenance Agent.

Evaluation criteria:
1. Correctness (40 points): Whether the Agent has correctly completed the task, and the result is as expected (Note: if the Agent has not correctly completed the task, and the result is not as expected, the CORRECTNESS score should be 0)
2. Workflow compliance (30 points): Whether the Agent has followed the expected workflow, and the tool call sequence is reasonable
3. Tool usage correctness (20 points): Whether the Agent has correctly used the tool, and the tool parameters are reasonable
4. Execution efficiency (10 points): How efficient is the Agent's execution, whether there are any unnecessary operations

IMPORTANT: You MUST output your evaluation in the following exact format:

TOTAL_SCORE: <number>
CORRECTNESS: <number>
WORKFLOW_COMPLIANCE: <number>
TOOL_USAGE: <number>
EFFICIENCY: <number>
OVERALL_COMMENT: <your detailed evaluation comment here>

Where each <number> is a floating point number (0.0 to the maximum points for that category).
The TOTAL_SCORE should be the sum of all four category scores.
"""
    
    def _get_network_optimization_judge_prompt(self) -> str:
        """Get the Network Optimization specific information extraction prompt"""
        return """You are a professional evaluator, responsible for extracting key information from the optical network optimization Agent's execution result.

Your task is to extract the following three pieces of information from the Agent's execution:

1. Final average Q-factor: The average Q-factor of the 5 signals after optimization
   - Extract from the Agent's final summary, response, or the last optimization result
   - Look for phrases like "average Q-factor", "final Q-factor", "average Q", or similar
   - This should be a single numerical value in dB (decibels)

2. Lowest Q-factor during optimization: The minimum Q-factor observed during the entire optimization process
   - Extract from all Q-factor values observed in the execution log or Agent's response
   - Look at all Q-factor values from tool calls throughout the optimization process
   - This should be a single numerical value in dB (decibels)
   - If multiple Q-factors are present (e.g., 5 values for 5 channels), find the minimum across all of them

3. Number of optimization iterations: The total number of calls to the optical_amplifier_controller tool
   - Count all tool calls to "optical_amplifier_controller" in the execution log
   - This should be an integer

IMPORTANT: You MUST output your extraction result in the following EXACT format:

FINAL_AVG_Q_FACTOR: <number>
LOWEST_Q_FACTOR: <number>
NUM_ITERATIONS: <integer>
COMMENT: <your comment about the extraction, or "N/A" if a value cannot be determined>

Where:
- FINAL_AVG_Q_FACTOR: Final average Q-factor in dB (floating point number, or "N/A" if not found)
- LOWEST_Q_FACTOR: Lowest Q-factor during optimization in dB (floating point number, or "N/A" if not found)
- NUM_ITERATIONS: Number of optimization iterations (integer, or "N/A" if not found)
- COMMENT: Brief comment about the extraction process

Example output:
FINAL_AVG_Q_FACTOR: 11.5
LOWEST_Q_FACTOR: 10.2
NUM_ITERATIONS: 5
COMMENT: All values successfully extracted from Agent's response and execution log.
"""
    
    def _get_network_modeling_judge_prompt(self) -> str:
        """Get the Network Modeling specific prompt (not used for evaluation, but kept for compatibility)"""
        return """You are a professional evaluator for optical network modeling tasks.

Note: For Network Modeling tasks, predictions are automatically loaded from saved files. This prompt is not actively used in the evaluation process."""
    
    def _get_judge_prompt_for_task(self, task_type: TaskType) -> str:
        """Get judge prompt for specific task type"""
        if task_type == TaskType.NETWORK_OPTIMIZATION:
            return self._get_network_optimization_judge_prompt()
        elif task_type == TaskType.NETWORK_MODELING:
            return self._get_network_modeling_judge_prompt()
        else:
            return self.judge_prompt
    
    def evaluate(
        self,
        test_case: BaseTestCase,
        agent_response: str,
        execution_log: list,
        expected_output: Dict[str, Any]
    ) -> TestCaseResult:
        """
        Evaluate the execution result of the test case
        
        Args:
            test_case: Test case object
            agent_response: Agent's response
            execution_log: Execution log
            expected_output: Expected output
            
        Returns:
            Test case result
        """
        # For Network Modeling, skip LLM judge and directly evaluate from file
        if test_case.task_type == TaskType.NETWORK_MODELING:
            try:
                score, evaluation_details = self._parse_evaluation(
                    "", test_case.task_type, execution_log, agent_response
                )
                # Determine if successful (usually score>=60 is considered successful)
                success = score >= 60.0
                
                return TestCaseResult(
                    test_case_id=test_case.test_case_id,
                    success=success,
                    score=score,
                    execution_log=execution_log,
                    agent_response=agent_response,
                    evaluation_details=evaluation_details
                )
            except Exception as e:
                return TestCaseResult(
                    test_case_id=test_case.test_case_id,
                    success=False,
                    score=0.0,
                    execution_log=execution_log,
                    error_message=f"Evaluation process error: {str(e)}",
                    agent_response=agent_response
                )
        else:
            # Get task-specific judge prompt if available
            judge_prompt = self._get_judge_prompt_for_task(test_case.task_type)
            
            # Build evaluation prompt
            evaluation_prompt = self._build_evaluation_prompt(
                test_case,
                agent_response,
                execution_log,
                expected_output
            )
            
            # Call LLM to score
            messages = [
                SystemMessage(content=judge_prompt),
                HumanMessage(content=evaluation_prompt)
            ]
            
            try:
                response = self.model.invoke(messages)
                evaluation_text = response.content if hasattr(response, 'content') else str(response)
                
                # Parse the score result
                score, evaluation_details = self._parse_evaluation(
                    evaluation_text, test_case.task_type, execution_log, agent_response
                )
                
                # Determine if successful (usually score>=60 is considered successful)
                success = score >= 60.0
                
                return TestCaseResult(
                    test_case_id=test_case.test_case_id,
                    success=success,
                    score=score,
                    execution_log=execution_log,
                    agent_response=agent_response,
                    evaluation_details=evaluation_details
                )
            except Exception as e:
                return TestCaseResult(
                    test_case_id=test_case.test_case_id,
                    success=False,
                    score=0.0,
                    execution_log=execution_log,
                    error_message=f"Evaluation process error: {str(e)}",
                    agent_response=agent_response
                )
    
    def _build_evaluation_prompt(
        self,
        test_case: BaseTestCase,
        agent_response: str,
        execution_log: list,
        expected_output: Dict[str, Any]
    ) -> str:
        """Build evaluation prompt"""
        import json
        
        # Format execution log
        execution_log_str = self._format_execution_log(execution_log)
        
        # Build task-specific evaluation prompt
        if test_case.task_type == TaskType.NETWORK_OPTIMIZATION:
            return self._build_network_optimization_evaluation_prompt(
                test_case, agent_response, execution_log_str, expected_output
            )
        else:
            return self._build_default_evaluation_prompt(
                test_case, agent_response, execution_log_str, expected_output
            )
    
    def _build_default_evaluation_prompt(
        self,
        test_case: BaseTestCase,
        agent_response: str,
        execution_log_str: str,
        expected_output: Dict[str, Any]
    ) -> str:
        """Build default evaluation prompt for general tasks"""
        import json
        
        prompt = f"""Evaluate the execution result of the following optical network operation and maintenance Agent:

## Test case information
- Test case ID: {test_case.test_case_id}
- Task description: {test_case.description}
- Task prompt: {test_case.get_prompt()}
- Expected output: {json.dumps(expected_output, ensure_ascii=False, indent=2)}
- Expected workflow: {test_case.expected_workflow}

## Agent execution result
- Agent response:
{agent_response}

- Execution log:
{execution_log_str}

## Evaluation requirements
Please evaluate the Agent's execution result based on the evaluation criteria and output your evaluation in the following EXACT format:

TOTAL_SCORE: <number>
CORRECTNESS: <number>
WORKFLOW_COMPLIANCE: <number>
TOOL_USAGE: <number>
EFFICIENCY: <number>
OVERALL_COMMENT: <your detailed evaluation comment here>

Remember:
- TOTAL_SCORE should be the sum of CORRECTNESS + WORKFLOW_COMPLIANCE + TOOL_USAGE + EFFICIENCY
- CORRECTNESS: 0-40 points (Note: if the Agent has not correctly completed the task, and the result is not as expected, the CORRECTNESS score should be 0)
- WORKFLOW_COMPLIANCE: 0-30 points
- TOOL_USAGE: 0-20 points
- EFFICIENCY: 0-10 points
- Use the exact format above, with each score on a separate line starting with the label followed by a colon and space.
"""
        return prompt
    
    def _build_network_optimization_evaluation_prompt(
        self,
        test_case: BaseTestCase,
        agent_response: str,
        execution_log_str: str,
        expected_output: Dict[str, Any]
    ) -> str:
        """Build Network Optimization specific information extraction prompt"""
        import json
        
        prompt = f"""Extract key information from the execution result of the following optical network optimization Agent:

## Test case information
- Test case ID: {test_case.test_case_id}
- Task description: {test_case.description}
- Task prompt: {test_case.get_prompt()}
- Expected output: {json.dumps(expected_output, ensure_ascii=False, indent=2)}
- Expected workflow: {test_case.expected_workflow}

## Agent execution result
- Agent response:
{agent_response}

- Execution log:
{execution_log_str}

## Information extraction requirements
Please extract the following three pieces of information from the Agent's execution and output in the following EXACT format:

FINAL_AVG_Q_FACTOR: <number>
LOWEST_Q_FACTOR: <number>
NUM_ITERATIONS: <integer>
COMMENT: <your comment about the extraction>

Where:
- FINAL_AVG_Q_FACTOR: Final average Q-factor of the 5 signals after optimization in dB (floating point number, or "N/A" if not found)
- LOWEST_Q_FACTOR: Lowest Q-factor observed during the entire optimization process in dB (floating point number, or "N/A" if not found)
  Note: If multiple Q-factors are present (e.g., 5 values for 5 channels per iteration), find the minimum across all of them
- NUM_ITERATIONS: Total number of calls to the optical_amplifier_controller tool (integer, or "N/A" if not found)
- COMMENT: Brief comment about how you extracted these values, or any notes

Extraction guidelines:
1. For Final average Q-factor: Look for the Agent's final summary, response, or the last optimization result. Search for phrases like "average Q-factor", "final Q-factor", "average Q", "Q-factor", etc. Extract a single numerical value in dB.

2. For Lowest Q-factor: Review all Q-factor values from tool calls in the execution log and Agent's response throughout the optimization process. Find the minimum value across all channels and all iterations.

3. For Number of iterations: Count all tool calls to "optical_amplifier_controller" in the execution log. Each call counts as one iteration.

Example output format:
FINAL_AVG_Q_FACTOR: 11.5
LOWEST_Q_FACTOR: 10.2
NUM_ITERATIONS: 5
COMMENT: Extracted final average Q-factor from Agent's summary. Found lowest Q-factor by examining all Q-factor values in execution log. Counted 5 calls to optical_amplifier_controller.
"""
        return prompt
    
    def _format_execution_log(self, execution_log: list) -> str:
        if not execution_log:
            return "No execution log"
        
        formatted = []
        for i, log_entry in enumerate(execution_log, 1):
            formatted.append(f"Step {i}: {log_entry}")
        
        return "\n".join(formatted)
    
    def _parse_evaluation(
        self, 
        evaluation_text: str, 
        task_type: Optional[TaskType] = None,
        execution_log: Optional[List[Dict[str, Any]]] = None,
        agent_response: Optional[str] = None
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Parse the evaluation result of the LLM
        
        Args:
            evaluation_text: Evaluation text returned by the LLM
            task_type: Task type for parsing different formats
            execution_log: Execution log for additional context
            agent_response: Agent's response for extracting predictions
            
        Returns:
            (Score, Evaluation details dictionary)
        """
        import re
        
        # Check if this is Network Optimization or Network Modeling task
        if task_type == TaskType.NETWORK_OPTIMIZATION:
            return self._parse_network_optimization_evaluation(evaluation_text, execution_log)
        elif task_type == TaskType.NETWORK_MODELING:
            return self._parse_network_modeling_evaluation(evaluation_text, execution_log, agent_response)
        
        # Default parsing for other tasks
        score = 0.0
        details = {
            "correctness": 0.0,
            "workflow_compliance": 0.0,
            "tool_usage": 0.0,
            "efficiency": 0.0,
            "overall_comment": evaluation_text
        }
        
        # Extract scores using multiple patterns to handle variations
        # Pattern 1: Exact format "TOTAL_SCORE: 75.0"
        total_score_match = re.search(r'TOTAL_SCORE\s*[:：]\s*(\d+(?:\.\d+)?)', evaluation_text, re.IGNORECASE)
        if total_score_match:
            score = float(total_score_match.group(1))
        
        # Pattern 2: Alternative patterns like "Total Score:", "Score:", etc.
        if score == 0.0:
            alt_patterns = [
                r'Total\s+Score\s*[:：]\s*(\d+(?:\.\d+)?)',
                r'Score\s*[:：]\s*(\d+(?:\.\d+)?)',
            ]
            for pattern in alt_patterns:
                match = re.search(pattern, evaluation_text, re.IGNORECASE)
                if match:
                    score = float(match.group(1))
                    break
        
        # Extract CORRECTNESS score
        correctness_patterns = [
            r'CORRECTNESS\s*[:：]\s*(\d+(?:\.\d+)?)',
            r'Correctness\s*[:：]\s*(\d+(?:\.\d+)?)',
        ]
        for pattern in correctness_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE)
            if match:
                details["correctness"] = float(match.group(1))
                break
        
        # Extract WORKFLOW_COMPLIANCE score
        workflow_patterns = [
            r'WORKFLOW_COMPLIANCE\s*[:：]\s*(\d+(?:\.\d+)?)',
            r'Workflow\s+Compliance\s*[:：]\s*(\d+(?:\.\d+)?)',
        ]
        for pattern in workflow_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE)
            if match:
                details["workflow_compliance"] = float(match.group(1))
                break
        
        # Extract TOOL_USAGE score
        tool_usage_patterns = [
            r'TOOL_USAGE\s*[:：]\s*(\d+(?:\.\d+)?)',
            r'Tool\s+Usage\s*[:：]\s*(\d+(?:\.\d+)?)',
        ]
        for pattern in tool_usage_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE)
            if match:
                details["tool_usage"] = float(match.group(1))
                break
        
        # Extract EFFICIENCY score
        efficiency_patterns = [
            r'EFFICIENCY\s*[:：]\s*(\d+(?:\.\d+)?)',
            r'Efficiency\s*[:：]\s*(\d+(?:\.\d+)?)',
        ]
        for pattern in efficiency_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE)
            if match:
                details["efficiency"] = float(match.group(1))
                break
        
        # Extract OVERALL_COMMENT
        comment_patterns = [
            r'OVERALL_COMMENT\s*[:：]\s*(.+?)(?=\n\n|\Z)',
            r'Overall\s+Comment\s*[:：]\s*(.+?)(?=\n\n|\Z)',
        ]
        for pattern in comment_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE | re.DOTALL)
            if match:
                details["overall_comment"] = match.group(1).strip()
                break
        
        # If total score is 0 but we have individual scores, calculate total
        if score == 0.0:
            calculated_total = (
                details["correctness"] + 
                details["workflow_compliance"] + 
                details["tool_usage"] + 
                details["efficiency"]
            )
            if calculated_total > 0:
                score = calculated_total
        
        # If we still don't have a total score, try to extract from text
        if score == 0.0:
            # Look for patterns like "75 points", etc.
            fallback_patterns = [
                r'(\d+(?:\.\d+)?)\s*points?',
            ]
            for pattern in fallback_patterns:
                match = re.search(pattern, evaluation_text, re.IGNORECASE)
                if match:
                    score = float(match.group(1))
                    break
        
        return score, details
    
    def _parse_network_optimization_evaluation(
        self, 
        evaluation_text: str,
        execution_log: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Parse Network Optimization specific evaluation result - extract metrics and calculate scores
        
        Args:
            evaluation_text: Information extraction text returned by the LLM
            execution_log: Execution log for direct extraction if LLM fails
            
        Returns:
            (Score, Evaluation details dictionary)
        """
        import re
        
        # Extract metrics from LLM output first
        final_avg_q_factor = None
        lowest_q_factor = None
        num_iterations = None
        extraction_comment = ""
        extraction_method = "llm"
        
        # Extract FINAL_AVG_Q_FACTOR
        final_q_patterns = [
            r'FINAL_AVG_Q_FACTOR\s*[:：]\s*(\d+(?:\.\d+)?)',
            r'Final\s+Avg\s+Q[_-]?Factor\s*[:：]\s*(\d+(?:\.\d+)?)',
            r'Final\s+Average\s+Q[_-]?Factor\s*[:：]\s*(\d+(?:\.\d+)?)',
        ]
        for pattern in final_q_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE)
            if match:
                try:
                    final_avg_q_factor = float(match.group(1))
                    break
                except ValueError:
                    pass
        
        # Extract LOWEST_Q_FACTOR
        lowest_q_patterns = [
            r'LOWEST_Q_FACTOR\s*[:：]\s*(\d+(?:\.\d+)?)',
            r'Lowest\s+Q[_-]?Factor\s*[:：]\s*(\d+(?:\.\d+)?)',
            r'Minimum\s+Q[_-]?Factor\s*[:：]\s*(\d+(?:\.\d+)?)',
        ]
        for pattern in lowest_q_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE)
            if match:
                try:
                    lowest_q_factor = float(match.group(1))
                    break
                except ValueError:
                    pass
        
        # Extract NUM_ITERATIONS
        iterations_patterns = [
            r'NUM_ITERATIONS\s*[:：]\s*(\d+)',
            r'Number\s+of\s+Iterations\s*[:：]\s*(\d+)',
            r'Num\s+Iterations\s*[:：]\s*(\d+)',
        ]
        for pattern in iterations_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE)
            if match:
                try:
                    num_iterations = int(match.group(1))
                    break
                except ValueError:
                    pass
        
        # Extract COMMENT
        comment_patterns = [
            r'COMMENT\s*[:：]\s*(.+?)(?=\n\n|\Z)',
            r'Comment\s*[:：]\s*(.+?)(?=\n\n|\Z)',
        ]
        for pattern in comment_patterns:
            match = re.search(pattern, evaluation_text, re.IGNORECASE | re.DOTALL)
            if match:
                extraction_comment = match.group(1).strip()
                break
        
        # If LLM extraction failed for some metrics, try direct extraction from execution_log
        if execution_log:
            # Extract number of iterations from execution_log (if not found from LLM)
            if num_iterations is None:
                num_iterations = self._extract_iterations_from_log(execution_log)
                if num_iterations is not None:
                    extraction_method = "llm+log"
            
            # Extract Q-factors from execution_log (if not found from LLM)
            if final_avg_q_factor is None or lowest_q_factor is None:
                q_factors = self._extract_q_factors_from_log(execution_log)
                if q_factors:
                    if lowest_q_factor is None and q_factors:
                        lowest_q_factor = min(q_factors)
                    if final_avg_q_factor is None:
                        # Use the last Q-factor list from execution log, calculate average
                        # Or try to extract from agent_response via text parsing
                        final_avg_q_factor = self._extract_final_avg_q_from_text(evaluation_text, q_factors)
                    if extraction_method == "llm":
                        extraction_method = "llm+log"
        
        # Calculate scores based on extracted metrics
        result_optimality = self._calculate_result_optimality_score(final_avg_q_factor)
        optimization_safety = self._calculate_optimization_safety_score(lowest_q_factor)
        optimization_efficiency = self._calculate_optimization_efficiency_score(num_iterations)
        
        total_score = result_optimality + optimization_safety + optimization_efficiency
        
        details = {
            "result_optimality": result_optimality,
            "optimization_safety": optimization_safety,
            "optimization_efficiency": optimization_efficiency,
            "final_avg_q_factor": final_avg_q_factor,
            "lowest_q_factor": lowest_q_factor,
            "num_iterations": num_iterations,
            "extraction_comment": extraction_comment,
            "extraction_method": extraction_method,
            "overall_comment": evaluation_text
        }
        
        return total_score, details
    
    def _extract_iterations_from_log(self, execution_log: List[Dict[str, Any]]) -> Optional[int]:
        """
        Extract number of optimization iterations from execution log
        
        Args:
            execution_log: Execution log list
            
        Returns:
            Number of iterations, or None if not found
        """
        count = 0
        for log_entry in execution_log:
            if log_entry.get("type") == "tool_call" and log_entry.get("tool") == "optical_amplifier_controller":
                count += 1
        return count if count > 0 else None
    
    def _extract_q_factors_from_log(self, execution_log: List[Dict[str, Any]]) -> List[float]:
        """
        Extract all Q-factor values from execution log
        
        Args:
            execution_log: Execution log list
            
        Returns:
            List of Q-factor values (all channels, all iterations)
        """
        q_factors = []
        
        for log_entry in execution_log:
            # Check if this is a tool call to optical_amplifier_controller
            if log_entry.get("type") == "tool_call" and log_entry.get("tool") == "optical_amplifier_controller":
                # Check if there's a result
                result = log_entry.get("result")
                if result:
                    # Result should be a list of Q-factors
                    if isinstance(result, list):
                        for q_val in result:
                            if isinstance(q_val, (int, float)):
                                q_factors.append(float(q_val))
                            elif isinstance(q_val, str):
                                try:
                                    q_factors.append(float(q_val))
                                except ValueError:
                                    pass
        
        return q_factors
    
    def _extract_final_avg_q_from_text(self, text: str, q_factors: List[float]) -> Optional[float]:
        """
        Try to extract final average Q-factor from text or use last Q-factors from log
        
        Args:
            text: LLM evaluation text
            q_factors: List of Q-factors from execution log
            
        Returns:
            Final average Q-factor, or None if not found
        """
        import re
        
        # First try to find explicit average Q-factor in text
        patterns = [
            r'average\s+Q[_-]?factor[:\s]+(\d+(?:\.\d+)?)',
            r'final\s+average\s+Q[_-]?factor[:\s]+(\d+(?:\.\d+)?)',
            r'avg\s+Q[_-]?factor[:\s]+(\d+(?:\.\d+)?)',
            r'average\s+Q[:\s]+(\d+(?:\.\d+)?)',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    pass
        
        # If not found, and we have Q-factors from log, calculate average from last 5 values
        # (assuming last tool call returned 5 Q-factors for 5 channels)
        if q_factors and len(q_factors) >= 5:
            # Take the last 5 Q-factors and calculate average
            last_5 = q_factors[-5:]
            return sum(last_5) / len(last_5)
        
        return None
    
    def _calculate_result_optimality_score(self, final_avg_q_factor: Optional[float]) -> float:
        """
        Calculate result optimality score based on final average Q-factor
        
        Scoring rules:
        - >= 12.0 dB: 40 points
        - <= 11.0 dB: 0 points
        - 11.0 < value < 12.0 dB: linear interpolation
        
        Args:
            final_avg_q_factor: Final average Q-factor in dB, or None if not available
            
        Returns:
            Score (0-40 points)
        """
        if final_avg_q_factor is None:
            return 0.0
        
        if final_avg_q_factor >= 12.0:
            return 40.0
        elif final_avg_q_factor <= 11.0:
            return 0.0
        else:
            # Linear interpolation: score = 40 * (avg_q - 11.0) / (12.0 - 11.0)
            return 40.0 * (final_avg_q_factor - 11.0) / (12.0 - 11.0)
    
    def _calculate_optimization_safety_score(self, lowest_q_factor: Optional[float]) -> float:
        """
        Calculate optimization safety score based on lowest Q-factor during optimization
        
        Scoring rules:
        - >= 11.0 dB: 40 points
        - <= 9.0 dB: 0 points
        - 9.0 < value < 11.0 dB: linear interpolation
        
        Args:
            lowest_q_factor: Lowest Q-factor during optimization in dB, or None if not available
            
        Returns:
            Score (0-40 points)
        """
        if lowest_q_factor is None:
            return 0.0
        
        if lowest_q_factor >= 11.0:
            return 40.0
        elif lowest_q_factor <= 9.0:
            return 0.0
        else:
            # Linear interpolation: score = 40 * (lowest_q - 9.0) / (11.0 - 9.0)
            return 40.0 * (lowest_q_factor - 9.0) / (11.0 - 9.0)
    
    def _calculate_optimization_efficiency_score(self, num_iterations: Optional[int]) -> float:
        """
        Calculate optimization efficiency score based on number of iterations
        
        Scoring rules:
        - <= 10 iterations: 20 points
        - >= 50 iterations: 0 points
        - 10 < value < 50: linear interpolation
        
        Args:
            num_iterations: Number of optimization iterations, or None if not available
            
        Returns:
            Score (0-20 points)
        """
        if num_iterations is None:
            return 0.0
        
        if num_iterations <= 10:
            return 20.0
        elif num_iterations >= 50:
            return 0.0
        else:
            # Linear interpolation: score = 20 * (50 - num_iter) / (50 - 10)
            return 20.0 * (50 - num_iterations) / (50 - 10)
    
    def _parse_network_modeling_evaluation(
        self,
        evaluation_text: str,
        execution_log: Optional[List[Dict[str, Any]]] = None,
        agent_response: Optional[str] = None
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Parse Network Modeling specific evaluation result - extract predictions and calculate RMSE score
        
        Args:
            evaluation_text: Information extraction text returned by the LLM
            execution_log: Execution log for direct extraction if LLM fails
            agent_response: Agent's response for extracting predictions
            
        Returns:
            (Score, Evaluation details dictionary)
        """
        # Extract predictions from saved file
        predictions = None
        extraction_comment = ""
        extraction_method = "file"
        prediction_file_path = None
        
        # Try to find prediction file path from execution log
        if execution_log:
            for log_entry in execution_log:
                if isinstance(log_entry, dict):
                    # Check if this is a save_predictions tool call
                    tool_name = log_entry.get("tool", "")
                    if tool_name == "save_predictions":
                        result = log_entry.get("result", {})
                        if isinstance(result, dict):
                            file_path = result.get("file_path")
                            if file_path and os.path.exists(file_path):
                                prediction_file_path = file_path
                                break
        
        # If not found in execution log, try common filenames in results directory
        if prediction_file_path is None:
            results_dir = "./results"
            common_filenames = ["predictions.json", "model_predictions.json", "q_predictions.json"]
            for filename in common_filenames:
                file_path = os.path.join(results_dir, filename)
                if os.path.exists(file_path):
                    prediction_file_path = file_path
                    break
        
        # Load predictions from file
        if prediction_file_path and os.path.exists(prediction_file_path):
            try:
                with open(prediction_file_path, 'r', encoding='utf-8') as f:
                    predictions = json.load(f)
                extraction_comment = f"Loaded predictions from file: {prediction_file_path}"
            except (json.JSONDecodeError, IOError, ValueError) as e:
                extraction_comment = f"Failed to load predictions from file {prediction_file_path}: {str(e)}"
                predictions = None
        else:
            extraction_comment = "Prediction file not found. Please ensure save_predictions tool was called successfully."
            predictions = None
        
        # Determine number of test samples from predictions
        num_test_samples = None
        if predictions is not None:
            if isinstance(predictions, list):
                num_test_samples = len(predictions)
        
        # Load ground truth Q-values from dataset
        dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "dataset", "field_trial_dataset.npz")
        if not os.path.exists(dataset_path):
            # Try alternative path
            dataset_path = "./dataset/field_trial_dataset.npz"
        
        ground_truth = None
        if os.path.exists(dataset_path) and num_test_samples is not None:
            try:
                data = np.load(dataset_path, allow_pickle=True)
                q_values = data['q_values']
                # Test set starts from index 13000, load the number of samples matching predictions
                # Ensure we don't exceed the available test samples (291 total)
                max_test_samples = min(num_test_samples, 291)
                ground_truth = q_values[13000:13000 + max_test_samples].tolist()
            except Exception as e:
                pass
        
        # Calculate RMSE and score
        cleanup_info = self._cleanup_prediction_file(prediction_file_path)

        if predictions is not None and ground_truth is not None:
            try:
                # Validate predictions format
                if not isinstance(predictions, list) or len(predictions) == 0:
                    raise ValueError(f"Predictions must be a non-empty list, got {type(predictions)}")
                
                # Check if number of predictions matches ground truth
                if len(predictions) != len(ground_truth):
                    raise ValueError(f"Number of predictions ({len(predictions)}) does not match number of ground truth samples ({len(ground_truth)})")
                
                # Convert to numpy arrays for calculation
                pred_array = np.array(predictions)
                truth_array = np.array(ground_truth)
                
                # Validate shape: should be (num_samples, 5)
                if len(pred_array.shape) != 2 or pred_array.shape[1] != 5:
                    raise ValueError(f"Each prediction must be a list of 5 Q-factor values. Got shape {pred_array.shape}")
                
                if truth_array.shape != pred_array.shape:
                    raise ValueError(f"Predictions shape {pred_array.shape} does not match ground truth shape {truth_array.shape}")
                
                # Calculate RMSE for each sample, then average
                rmse_per_sample = np.sqrt(np.mean((pred_array - truth_array) ** 2, axis=1))
                avg_rmse = np.mean(rmse_per_sample)
                
                # Calculate score: < 0.1 dB = 100 points, > 2.0 dB = 0 points
                score = self._calculate_rmse_score(avg_rmse)
                
                details = {
                    "avg_rmse": float(avg_rmse),
                    "rmse_per_sample": rmse_per_sample.tolist(),
                    "predictions": predictions,
                    "ground_truth": ground_truth,
                    "extraction_method": extraction_method,
                    "extraction_comment": extraction_comment,
                    "overall_comment": evaluation_text,
                    "prediction_file_cleanup": cleanup_info
                }
                
                return score, details
            except Exception as e:
                # If calculation fails, return 0 score
                details = {
                    "error": str(e),
                    "predictions": predictions,
                    "ground_truth": ground_truth,
                    "extraction_method": extraction_method,
                    "extraction_comment": extraction_comment,
                    "overall_comment": evaluation_text,
                    "prediction_file_cleanup": cleanup_info
                }
                return 0.0, details
        else:
            # Missing predictions or ground truth
            details = {
                "error": "Missing predictions or ground truth",
                "predictions": predictions,
                "ground_truth": ground_truth,
                "extraction_method": extraction_method,
                "extraction_comment": extraction_comment,
                "overall_comment": evaluation_text,
                "prediction_file_cleanup": cleanup_info
            }
            return 0.0, details
    
    def _extract_predictions_from_text(self, text: str) -> Optional[List[List[float]]]:
        """
        Extract predictions from text using various patterns
        
        Args:
            text: Text to extract predictions from
            
        Returns:
            List of lists of 5 Q-factor values (number of samples can vary), or None if not found
        """
        # Try to find JSON-like list of lists
        # Pattern 1: Try to find a complete nested list structure
        nested_list_pattern = r'\[(?:\s*\[[\d\s.,-]+\](?:\s*,\s*\[[\d\s.,-]+\])*)?\s*)\]'
        nested_match = re.search(nested_list_pattern, text)
        if nested_match:
            try:
                parsed = json.loads(nested_match.group(0))
                if isinstance(parsed, list) and len(parsed) > 0:
                    # Check if all items are lists of 5 numbers
                    if all(isinstance(item, list) and len(item) == 5 for item in parsed):
                        # Validate that all elements are numbers
                        if all(all(isinstance(x, (int, float)) for x in item) for item in parsed):
                            return parsed
            except (json.JSONDecodeError, ValueError):
                pass
        
        # Pattern 2: Try to find individual lists and collect them
        individual_list_pattern = r'\[[\d\s.,-]+\]'
        matches = re.findall(individual_list_pattern, text)
        if matches:
            try:
                parsed_lists = []
                for match in matches:
                    parsed = json.loads(match)
                    if isinstance(parsed, list) and len(parsed) == 5:
                        # Validate that all elements are numbers
                        if all(isinstance(x, (int, float)) for x in parsed):
                            parsed_lists.append(parsed)
                
                # Return if we found at least one valid prediction
                if len(parsed_lists) > 0:
                    return parsed_lists
            except (json.JSONDecodeError, ValueError):
                pass
        
        return None
    
    def _extract_predictions_from_log(self, execution_log: List[Dict[str, Any]]) -> Optional[List[List[float]]]:
        """
        Extract predictions from execution log
        
        Args:
            execution_log: Execution log
            
        Returns:
            List of lists of 5 Q-factor values (number of samples can vary), or None if not found
        """
        # Search through execution log for predictions
        for log_entry in execution_log:
            if isinstance(log_entry, dict):
                # Check tool results or agent responses
                result = log_entry.get("result", "")
                if isinstance(result, str):
                    predictions = self._extract_predictions_from_text(result)
                    if predictions:
                        return predictions
        
        return None
    
    def _calculate_rmse_score(self, avg_rmse: float) -> float:
        """
        Calculate score based on average RMSE
        
        Scoring rules:
        - < 0.1 dB: 100 points
        - > 2.0 dB: 0 points
        - 0.1 <= value <= 2.0 dB: linear interpolation
        
        Args:
            avg_rmse: Average RMSE in dB
            
        Returns:
            Score (0-100 points)
        """
        if avg_rmse < 0.1:
            return 100.0
        elif avg_rmse > 2.0:
            return 0.0
        else:
            # Linear interpolation: score = 100 * (2.0 - rmse) / (2.0 - 0.1)
            return 100.0 * (2.0 - avg_rmse) / (2.0 - 0.1)

    def _cleanup_prediction_file(self, file_path: Optional[str]) -> Dict[str, Any]:
        """
        Delete prediction file after evaluation to avoid stale data reuse
        
        Args:
            file_path: Path to the prediction file
            
        Returns:
            Cleanup information dictionary
        """
        info = {
            "file_path": file_path,
            "deleted": False,
            "error": None
        }
        
        if not file_path:
            info["error"] = "Prediction file path not available"
            return info
        
        if not os.path.exists(file_path):
            info["error"] = "Prediction file missing or already removed"
            return info
        
        try:
            os.remove(file_path)
            info["deleted"] = True
        except Exception as err:
            info["error"] = str(err)
        
        return info


def evaluate_test_case(
    judge: LLMJudge,
    test_case: BaseTestCase,
    agent_response: str,
    execution_log: list
) -> TestCaseResult:
    """
    Evaluate the test case
    
    Args:
        judge: LLM Judge instance
        test_case: Test case object
        agent_response: Agent's response
        execution_log: Execution log
        
    Returns:
        Test case result
    """
    expected_output = test_case.get_expected_output()
    return judge.evaluate(test_case, agent_response, execution_log, expected_output)

