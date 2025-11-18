"""
AutoONBench main entry
For running the Benchmark of the autonomous optical network LLM Agent
"""
import os
import sys
import yaml
from pathlib import Path
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

from src.benchmark.benchmark_runner import BenchmarkRunner, run_benchmark
from src.test_cases.base_test_case import TaskType


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load the configuration file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def create_model(model_config: dict):
    """Create the language model based on the configuration"""
    provider = model_config.get("provider", "openai")
    model_name = model_config.get("model_name", "gpt-4")
    temperature = model_config.get("temperature", 0.0)
    api_key = model_config.get("api_key", "")
    base_url = model_config.get("base_url", None)
    
    # Handle environment variables
    if api_key.startswith("${") and api_key.endswith("}"):
        env_var = api_key[2:-1]
        api_key = os.getenv(env_var, "")
    
    if provider == "openai":
        kwargs = {
            "model": model_name,
            "temperature": temperature,
            "api_key": api_key
        }
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOpenAI(**kwargs)
    elif provider == "anthropic":
        return ChatAnthropic(
            model=model_name,
            temperature=temperature,
            api_key=api_key
        )
    elif provider == "deepseek":
        # DeepSeek uses OpenAI-compatible API via ARK
        # Priority: environment variable > config api_key
        env_key = os.getenv("ARK_API_KEY")
        final_api_key = env_key if env_key else api_key
        
        if not final_api_key or final_api_key.strip() == "":
            raise ValueError(
                "DeepSeek API key is missing or empty. Please ensure:\n"
                "1. Set ARK_API_KEY environment variable: export ARK_API_KEY='your_key'\n"
                "2. Or provide api_key in config.yaml (can use ${ARK_API_KEY} format)"
            )
        
        return ChatOpenAI(
            model=model_name,
            api_key=final_api_key.strip(),
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            temperature=temperature
        )
    elif provider == "qwen":
        # Qwen uses OpenAI-compatible API via DashScope
        # Priority: environment variable > config api_key
        env_key = os.getenv("DASHSCOPE_API_KEY")
        final_api_key = env_key if env_key else api_key
        
        if not final_api_key or final_api_key.strip() == "":
            raise ValueError(
                "Qwen API key is missing or empty. Please ensure:\n"
                "1. Set DASHSCOPE_API_KEY environment variable: export DASHSCOPE_API_KEY='your_key'\n"
                "2. Or provide api_key in config.yaml (can use ${DASHSCOPE_API_KEY} format)"
            )
        
        return ChatOpenAI(
            model=model_name,
            api_key=final_api_key.strip(),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=temperature
        )
    else:
        raise ValueError(f"Unsupported model provider: {provider}. Supported providers: openai, anthropic, deepseek, qwen")


def main():
    """Main function"""
    # Load configuration
    config = load_config()
    
    # Create Agent model
    agent_model_config = config["agent"]["model"]
    agent_model = create_model(agent_model_config)
    
    # Create Judge model
    judge_model_config = config["judge"]["model"]
    judge_model = create_model(judge_model_config)
    
    # Get the task types to run
    task_type_names = config["benchmark"].get("task_types", [])
    if task_type_names:
        task_types = [TaskType(name) for name in task_type_names]
    else:
        task_types = None  # Run all types
    
    # Get Agent configuration (state_modifier and debug for each task type)
    agent_config = config["agent"]
    # Remove model configuration, only keep the configuration for each task type
    agent_task_config = {k: v for k, v in agent_config.items() if k != "model"}
    
    # Get RAG document directory, model directory, and dataset path
    rag_directory = config.get("tools", {}).get("rag_directory", "./docs")
    model_directory = config.get("tools", {}).get("model_directory", "./dataset")
    dataset_path = config.get("tools", {}).get("dataset_path", "./dataset/field_trial_dataset.npz")
    
    # Run Benchmark
    print("=" * 60)
    print("AutoONBench - Autonomous Optical Network LLM Agent Benchmark")
    print("=" * 60)
    
    output_dir = config["benchmark"]["output"]["results_dir"]
    os.makedirs(output_dir, exist_ok=True)
    
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"benchmark_results_{timestamp}.json")
    
    results = run_benchmark(
        agent_model=agent_model,
        judge_model=judge_model,
        task_types=task_types,
        output_path=output_path,
        agent_config=agent_task_config,
        rag_directory=rag_directory,
        model_directory=model_directory,
        dataset_path=dataset_path
    )
    
    # Print report
    print("\n" + "=" * 60)
    print("Benchmark completed")
    print("=" * 60)
    report = results["report"]
    print(f"Total test cases: {report['total_cases']}")
    print(f"Passed test cases: {report['passed_cases']}")
    print(f"Failed test cases: {report['failed_cases']}")
    print(f"Pass rate: {report['pass_rate']:.2%}")
    print(f"Average score: {report['average_score']:.2f}")
    print("\nTask type statistics:")
    for task_type, stats in report["task_type_statistics"].items():
        print(f"  {task_type}:")
        print(f"    Total: {stats['total']}")
        print(f"    Passed: {stats['passed']}")
        print(f"    Average score: {stats['avg_score']:.2f}")
    
    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()

