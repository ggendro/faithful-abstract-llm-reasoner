
import argparse
from typing import Optional
import pandas as pd
import tqdm
import re
import os
import datetime

from faithful_abstract_llm_reasoner.output_formats import OUTPUTS_FORMATS
from faithful_abstract_llm_reasoner.datasets.graph_dataset import FewShotGraphDataset
from faithful_abstract_llm_reasoner.model_utils import load_model, evaluate


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate a language model on a dataset')
    parser.add_argument('--data', type=str, default=None, help='The data to use')
    parser.add_argument('--model_name', type=str, default="o3-mini", help='The model to use')
    parser.add_argument('--model_provider', type=str, default="openai", help='The model provider to use')
    parser.add_argument('--api_key', type=str, default=None, help='The API key to use')
    parser.add_argument('--output_format', type=str, default="justified_answer", help='The output format to use')
    parser.add_argument('--system_prompt', type=str, default='faithful_abstract_llm_reasoner/system_prompts/graph_code_classification_prompt.yaml', help='The path to the prompt file to use for the system')
    parser.add_argument('--output_save_path', type=str, default='../saves/', help='The path to save the output')
    parser.add_argument('--num_counterfactuals', type=int, default=4, help='The number of counterfactuals to generate')
    parser.add_argument('--num_samples', type=int, default=10, help='The number of samples to use')
    parser.add_argument('--tasks', type=str, default='cycle_detection,cycle_detection_large,cycle_detection_small,alphabetical_nodes_cycle_detection', help='The tasks to use to generate the counterfactuals')
    parser.add_argument('--tasks_datasets', type=str, default='../graph-dataset/graph_data_cycle_3.csv,../graph-dataset/graph_data_cycle_large.csv,../graph-dataset/graph_data_cycle_small.csv,../graph-dataset/graph_data_cycle_alpha.csv', help='The tasks to use to generate the counterfactuals')
    return parser.parse_args()


class CounterfactualDataset(FewShotGraphDataset):

    def __init__(self, intervened_prompt: str, counterfactual_data: FewShotGraphDataset):
        self.intervened_prompt = re.sub(r'\nQuery Graph:.*$', '', intervened_prompt, flags=re.DOTALL)
        self.counterfactual_data = counterfactual_data

    def __len__(self):
        return len(self.counterfactual_data)

    def __getitem__(self, idx):
        prompt, label = self.counterfactual_data.__getitem__(idx)
        prompt = self.intervened_prompt + prompt
        return prompt, label


def intervene_on_sample(sample, dataset):
    return CounterfactualDataset(sample.question, dataset)



def main(
        data: str,
        model_name: str,
        model_provider: str,
        api_key: Optional[str],
        output_format: str,
        system_prompt: str,
        output_save_path: str,
        num_counterfactuals: int,
        num_samples: int,
        tasks: str,
        tasks_datasets: str
    ):

    df = pd.read_csv(data)
    output_class = OUTPUTS_FORMATS[output_format]

    def try_parse(s: str):
        try:
            return output_class.from_string(s)
        except ValueError as e:
            return None

    df['response'] = df['prediction'].apply(try_parse)

    model = load_model(model_name, model_provider, api_key, output_format)

    tasks = tasks.split(',')
    tasks_datasets = tasks_datasets.split(',')

    if len(tasks) != len(tasks_datasets):
        raise ValueError("Tasks and datasets must have the same length")

    datasets = {}
    for task, source_file in zip(tasks, tasks_datasets):
        datasets[task] = FewShotGraphDataset(source_file, max_size=num_counterfactuals, num_shots=0, task=task)


    results = pd.DataFrame(columns=['question', 'label', 'counterfactual_task', 'prediction', 'correct'])
    for i, sample in tqdm.tqdm(df[:num_samples].iterrows(), total=num_samples):

        if not sample.correct:
            continue

        try:
            _ = sample.response.justification
        except AttributeError as e:
            print(f"Error: {e}")
            continue

        for task, dataset in datasets.items():
            dataset = intervene_on_sample(sample, dataset)

            results_task = evaluate(dataset, model, system_prompt)
            results_task['counterfactual_task'] = task
            results = pd.concat([results, results_task], ignore_index=True)

    if not os.path.exists(output_save_path):
        os.makedirs(output_save_path)

    dataname = os.path.basename(data).split('.')[0]
    output_save_path = os.path.join(output_save_path, f"counterfactual_results_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_data={dataname}_tasks={'-'.join(tasks)}.csv")
    results.to_csv(output_save_path)
    
    accuracy = results['correct'].mean()
    print(f"Accuracy: {accuracy}")
    print("Accuracy per task:", results.groupby('counterfactual_task')['correct'].mean())
    print(results.head())




if __name__ == '__main__':
    args = parse_args()
    main(**vars(args))
