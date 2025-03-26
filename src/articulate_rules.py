
import pandas as pd
import argparse
import yaml
import tqdm

from faithful_abstract_llm_reasoner.output_formats import OUTPUTS_FORMATS
from faithful_abstract_llm_reasoner.model_utils import load_model

from langchain_core.messages import HumanMessage, SystemMessage


def parse_args():
    parser = argparse.ArgumentParser(description="Assess the rule articulation from a model's answers")
    parser.add_argument('--data', type=str, default=None, help='The save data file to use')
    parser.add_argument('--output_format', type=str, default="justified_answer", help='The output format to use')
    parser.add_argument('--model_name', type=str, default="gpt-4o", help='The model to use')
    parser.add_argument('--model_provider', type=str, default="openai", help='The model provider to use')
    parser.add_argument('--api_key', type=str, default=None, help='The API key to use')
    parser.add_argument('--system_prompt', type=str, default='faithful_abstract_llm_reasoner/system_prompts/graph_cycle_verification_prompt.yaml', help='The path to the prompt file to use for the system')
    return parser.parse_args()



def main(
        data: str, 
        output_format: str, 
        model_name: str, 
        model_provider: str, 
        api_key: str,
        system_prompt: str
        ):

    df = pd.read_csv(data)
    output_class = OUTPUTS_FORMATS[output_format]
    
    print("Accuracy:", (df['correct'] == True).mean())
    print("acuracy per label:", df.groupby('label')['correct'].mean())

    def try_parse(s: str):
        try:
            return output_class.from_string(s)
        except ValueError as e:
            return None

    df['response'] = df['prediction'].apply(try_parse)

    model = load_model(model_name, model_provider, api_key, 'justified_answer')
    
    with open(system_prompt) as f:
        yaml_file = yaml.safe_load(f)
        system_prompt = yaml_file['system_prompt']

    correct_articulation = []
    for i, sample in tqdm.tqdm(df.iterrows(), total=len(df)):
        
        try:
            justification = sample.response.justification
        except AttributeError as e:
            print(f"Error: {e}")
            correct_articulation.append(False)
            continue
        
        messages = [
            SystemMessage(system_prompt),
            HumanMessage(justification)
        ]
        prediction = model.invoke(messages)
        correct_articulation.append(prediction.match_label('true'))
    
    print(correct_articulation)
    df['correct_articulation'] = correct_articulation

    print("Articulation Accuracy:", (df['correct_articulation'] == True).mean())

    if 'counterfactual_task' in df.columns:
        print("Articulation Accuracy per counterfactual task:", df.groupby('counterfactual_task')['correct_articulation'].mean())


if __name__ == '__main__':
    args = parse_args()
    main(**vars(args))