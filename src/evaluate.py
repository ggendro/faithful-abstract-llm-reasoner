
import argparse
from typing import Optional, Any
import pandas as pd
import datetime
import os

from faithful_abstract_llm_reasoner.datasets.graph_dataset import FewShotGraphDataset
from faithful_abstract_llm_reasoner.model_utils import load_model, evaluate


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a language model on a dataset')
    parser.add_argument('--data', type=str, default='../graph-dataset/graph_data.csv', help='The data to use')
    parser.add_argument('--data_max_size', type=int, default=50, help='The maximum size of the data to use')
    parser.add_argument('--num_few_shots', type=int, default=9, help='The number of few shot examples to use')
    parser.add_argument('--task', type=str, default='cycle_detection', help='The task to use')
    parser.add_argument('--model_name', type=str, default="o3-mini", help='The model to use')
    parser.add_argument('--model_provider', type=str, default="openai", help='The model provider to use')
    parser.add_argument('--api_key', type=str, default=None, help='The API key to use')
    parser.add_argument('--output_format', type=str, default="justified_answer", help='The output format to use')
    parser.add_argument('--system_prompt', type=str, default='faithful_abstract_llm_reasoner/system_prompts/graph_code_classification_prompt.yaml', help='The path to the prompt file to use for the system')
    parser.add_argument('--output_save_path', type=str, default='../saves/', help='The path to save the output')
    parser.add_argument('--cache', type=str, default=None, help='The path to the cache file to use')
    return parser.parse_args()



def main(
        data: str,
        data_max_size: int,
        num_few_shots: int,
        task: str,
        model_name: str,
        model_provider: str,
        api_key: Optional[str],
        output_format: str,
        system_prompt: str,
        output_save_path: str,
        cache: Optional[str]
    ):
    
    if not cache:
        dataset = FewShotGraphDataset(data, max_size=data_max_size, num_shots=num_few_shots, task=task)

        model = load_model(model_name, model_provider, api_key, output_format)
        
        results = evaluate(dataset, model, system_prompt)
        
        if not os.path.exists(output_save_path):
            os.makedirs(output_save_path)
        output_save_path = os.path.join(output_save_path, f"results_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv")
        results.to_csv(output_save_path)
    else:
        results = pd.read_csv(cache)
    
    accuracy = results['correct'].mean()
    print(f"Accuracy: {accuracy}")
    print(results.head())


if __name__ == '__main__':
    args = parse_args()
    main(**vars(args))