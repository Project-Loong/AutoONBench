# AutoONBench

**Autonomous Optical Network LLM Agent Benchmark**

AutoONBench is a comprehensive benchmark framework for systematically evaluating the capabilities of LLM agents in optical communication network operations and maintenance tasks. The benchmark assesses agent performance across five distinct task categories using LLM-as-a-judge evaluation methodology.

## Overview

AutoONBench primarily evaluates agentic systems (such as single agents, multi-agent systems, or other forms of intelligent agent systems), rather than being limited to LLMs alone. The evaluated systems can flexibly call external tools, retrieve knowledge, or utilize other AIs as needed to accomplish tasks. The AutoONBench test environment consists of four main components: **tools** (task-related operational tools), **docs** (RAG knowledge base documents), a **dataset** (collected from field-trial experiments), and a **digital twin** (emulating a real optical network for agent interaction). These components collectively support the execution of test cases, where each case targets a specific sub-task in network operations and maintenance, comprehensively assessing the agentic system’s operational, reasoning, and decision-making abilities. The evaluation process is conducted through an LLM judge with automated scoring capability.

Additionally, to facilitate evaluation of LLM's ability, we provide a simple single agent based on the ReAct agent, along with basic RAG (retrieval-augmented generation) functionality, allowing users to directly run LLM capability tests within this framework.

## Task Categories

The benchmark covers five main task types:

1. **Service Management**: Evaluates agents' ability to establish and terminate optical network services. Agents must follow workflows and call appropriate tools to establish or terminate services between nodes.

2. **Network Maintenance**: Assesses agents' execution capabilities for optical network maintenance tasks. Agents assist in automated operations for tasks like fiber cutover.

3. **Failure Handling**: Tests agents' ability to leverage domain knowledge for fault localization in optical networks.

4. **Network Optimization**: Evaluates agents' capability to adjust amplifier gains and tilts across the network to achieve optimal signal performance.

5. **Network Modeling**: Tests agents' ability to build physical-layer models based on training datasets and predict signal quality of transmision for test samples.

## Features

- **ReAct Agent Framework**: Built on LangChain/LangGraph's ReAct agent architecture
- **LLM-as-a-Judge Evaluation**: Automated scoring using LLM evaluators
- **RAG Integration**: Retrieval Augmented Generation tools for domain knowledge access
- **Digital Twin**: A pre-trained neural network model based on data collected from field-deployed networks for real network emulation
- **Comprehensive Tool Suite**: Specialized tools for each task category
- **Flexible Configuration**: YAML-based configuration for models, agents, and evaluation criteria
- **Detailed Logging**: Complete execution logs and evaluation details in JSON format

## Project Structure

```
AutoONBench/
├── config/
│   └── config.yaml              # Main configuration file
├── dataset/                      # Neural network models and datasets
│   ├── neural_network.pth       # Pre-trained neural network model
│   ├── scaler_x_nn.save         # Input scaler for neural network
│   ├── scaler_y_nn.save         # Output scaler for neural network
│   ├── field_trial_dataset.npz  # Dataset for network modeling
│   ├── load_nn_model.py          # Model loading utilities
│   └── load_dataset.py           # Dataset loading utilities
├── docs/                         # RAG document directory
│   ├── service_management_guide.txt
│   ├── network_maintenance_guide.txt
│   ├── failure_handling_guide.txt
│   ├── network_optimization_guide.txt
│   └── network_modeling_guide.txt
├── results/                      # Benchmark results output directory
├── src/
│   ├── agent/                   # Agent definitions
│   │   └── agent_factory.py     # Agent creation and factory
│   ├── tools/                   # Tool interfaces and implementations
│   │   ├── base_tool.py         # Base tool class
│   │   ├── rag_tool.py          # RAG tool implementation
│   │   ├── service_management_tools.py
│   │   ├── network_maintenance_tools.py
│   │   ├── failure_handling_tools.py
│   │   ├── network_optimization_tools.py
│   │   └── network_modeling_tools.py
│   ├── test_cases/              # Test case definitions
│   │   ├── base_test_case.py    # Base test case class
│   │   ├── service_management_cases.py
│   │   ├── network_maintenance_cases.py
│   │   ├── failure_handling_cases.py
│   │   ├── network_optimization_cases.py
│   │   └── network_modeling_cases.py
│   ├── evaluator/               # Evaluation system
│   │   └── llm_judge.py         # LLM-as-a-judge implementation
│   └── benchmark/               # Benchmark runner
│       └── benchmark_runner.py  # Main benchmark execution logic
├── main.py                      # Main entry point
├── requirements.txt              # Python dependencies
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, for PyTorch with CUDA support)

### Setup

1. **Clone the repository**:
```bash
git clone <repository_url>
cd AutoONBench
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**:
```bash
# For OpenAI
export OPENAI_API_KEY="your_openai_api_key_here"

# For Anthropic
export ANTHROPIC_API_KEY="your_anthropic_api_key_here"

# For DeepSeek (via ARK)
export ARK_API_KEY="your_ark_api_key_here"

# For Qwen (via DashScope)
export DASHSCOPE_API_KEY="your_dashscope_api_key_here"
```

5. **Configure the benchmark**:
   - Edit `config/config.yaml` to set your model preferences and API keys
   - Ensure dataset files are in the `dataset/` directory
   - Ensure RAG documents are in the `docs/` directory

## Configuration

The benchmark is configured through `config/config.yaml`. Key configuration sections:

### Agent Configuration
- **Model settings**: Provider (OpenAI/Anthropic/DeepSeek/Qwen), model name, temperature
  - **OpenAI**: Standard OpenAI models (gpt-4o, gpt-4, etc.)
  - **Anthropic**: Claude models (claude-3-opus, claude-3-sonnet, etc.)
  - **DeepSeek**: DeepSeek models via ARK API (e.g., deepseek-v3-241226)
  - **Qwen**: Qwen models via DashScope API (e.g., qwen-max, qwen-plus)
- **Task-specific settings**: Custom `state_modifier` (system prompts) and debug flags for each task type

### Judge Configuration
- **Model settings**: Provider, model name, temperature for evaluation
- **Evaluation criteria**: Pass threshold and custom judge prompts

### Benchmark Configuration
- **Task types**: Select which task categories to run
- **Output settings**: Results directory and report format

### Tools Configuration
- **RAG directory**: Path to RAG documents
- **Model directory**: Path to neural network models
- **Dataset path**: Path to network modeling dataset

## Usage

### Running the Full Benchmark

```bash
python main.py
```

This will run all configured task types and save results to `results/benchmark_results_<timestamp>.json`.

### Running Specific Task Types

Edit `config/config.yaml` and modify the `benchmark.task_types` section:

```yaml
benchmark:
  task_types:
    - "network_optimization"
    - "network_modeling"
```

### Understanding Results

Results are saved as JSON files containing:
- Test case information (ID, description, task type)
- Agent execution logs (tool calls, arguments, results)
- Evaluation details (scores, comments, metrics)
- Summary statistics (pass rate, average scores per task type)

## Evaluation System

### General Tasks (Service Management, Network Maintenance, Failure Handling)

Scoring criteria (total 100 points):
- **Correctness (40 points)**: Whether the task was completed correctly
- **Workflow Compliance (30 points)**: Adherence to expected workflows
- **Tool Usage (20 points)**: Correct and appropriate tool usage
- **Efficiency (10 points)**: Execution efficiency and absence of unnecessary operations

### Network Optimization

Scoring criteria (total 100 points):
- **Result Optimality (40 points)**: Final average Q-factor performance
  - ≥ 12.0 dB: 40 points
  - ≤ 11.0 dB: 0 points
  - Linear interpolation between
- **Optimization Safety (40 points)**: Lowest Q-factor during optimization
  - ≥ 11.0 dB: 40 points
  - ≤ 9.0 dB: 0 points
  - Linear interpolation between
- **Optimization Efficiency (20 points)**: Number of optimization iterations
  - ≤ 10 iterations: 20 points
  - ≥ 50 iterations: 0 points
  - Linear interpolation between

### Network Modeling

Scoring criteria (total 100 points):
- Based on **Root Mean Square Error (RMSE)** between predictions and ground truth
- **< 0.1 dB**: 100 points
- **> 2.0 dB**: 0 points
- **Linear interpolation** between 0.1 and 2.0 dB

Predictions are automatically loaded from saved JSON files created by the `save_predictions` tool.

## Development Guide

### Adding a New Tool

1. Create a tool class in the appropriate file (e.g., `src/tools/service_management_tools.py`)
2. Inherit from `BaseTool` and implement:
   - `_execute()`: Core tool logic
   - `to_langchain_tool()`: Convert to LangChain-compatible tool using `@tool` decorator
3. Register the tool in the corresponding `get_*_tools()` function

Example:
```python
class MyTool(BaseTool):
    def _execute(self, param1: str, **kwargs):
        # Tool logic here
        return result
    
    def to_langchain_tool(self):
        tool_instance = self
        @tool
        def my_tool(param1: str) -> Dict[str, Any]:
            """Tool description"""
            return tool_instance._execute(param1=param1)
        return my_tool
```

### Adding a New Test Case

1. Create a test case class in the appropriate file (e.g., `src/test_cases/service_management_cases.py`)
2. Inherit from `BaseTestCase` and implement:
   - `get_prompt()`: Task description and requirements
   - `get_expected_output()`: Expected output description
3. Register the case in the corresponding `get_*_cases()` function

Example:
```python
class MyTestCase(BaseTestCase):
    def __init__(self):
        super().__init__(
            test_case_id="SM_XXX",
            task_type=TaskType.SERVICE_MANAGEMENT,
            description="Test case description",
            expected_workflow=["tool1", "tool2"]
        )
    
    def get_prompt(self) -> str:
        return "Detailed task prompt..."
    
    def get_expected_output(self):
        return "Expected output description"
```

### Customizing Agent Behavior

Modify `state_modifier` in `config/config.yaml` for each task type to customize the agent's system prompt:

```yaml
agent:
  service_management:
    state_modifier: "Your custom system prompt here"
    debug: false
```

## Notes

- **Tool Implementation**: Many tools provide interface stubs that need to be implemented based on actual requirements
- **Model Files**: Ensure neural network model files (`.pth`, `.save`) are in the `dataset/` directory
- **Dataset Files**: Network modeling requires `field_trial_dataset.npz` in the `dataset/` directory
- **API Keys**: Configure API keys via environment variables or `config.yaml`
- **Results**: All results are saved in JSON format with detailed execution logs

## License

AutoONBench is  licensed under the Apache License 2.0.

This project makes use of openly available components, including [LangChain](https://github.com/langchain-ai/langchain) and [LangGraph](https://github.com/langchain-ai/langgraph) (and their ReAct implementation), both licensed under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

<!-- ## Citation

If you use AutoONBench in your research, please cite:

```bibtex
[Citation information to be added]
``` -->
