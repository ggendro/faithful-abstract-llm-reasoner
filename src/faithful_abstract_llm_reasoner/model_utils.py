
from typing import Optional
import yaml
import pandas as pd
import tqdm

from faithful_abstract_llm_reasoner.output_formats import OUTPUTS_FORMATS

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage



def load_model(
    model_name: str, 
    model_provider: str, 
    api_key: Optional[str] = None,
    output_format: Optional[str] = "justified_answer"
    ):

    model = init_chat_model(model_name, model_provider=model_provider, api_key=api_key)

    if output_format is not None:
        model = model.with_structured_output(OUTPUTS_FORMATS[output_format])

    return model


def evaluate(data, model, system_prompt: Optional[str] = None):
    messages = []
    if system_prompt is not None:
        with open(system_prompt) as f:
            yaml_file = yaml.safe_load(f)
            system_prompt = yaml_file['system_prompt']
            messages.append(SystemMessage(system_prompt))


    results = pd.DataFrame(columns=['question', 'label', 'prediction', 'correct'])
    
    for x, y in tqdm.tqdm(data):
        try:
            prediction = model.invoke(messages + [HumanMessage(x)])
            correct = prediction.match_label(y)
        except Exception as e:
            print(f"Error: {e}")
            prediction = e
            correct = False
        results.loc[len(results)] = [x, y, prediction, correct]

    return results