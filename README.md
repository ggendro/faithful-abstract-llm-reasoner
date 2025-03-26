# Faithful Cycle Detection with Large Language Models

## Overview

This project investigates how well a Language Model (LLM) can articulate in natural language the rules it uses for a classification task. The goal is to evaluate whether LLMs can learn classification tasks accurately and articulate the rules they have learned in a faithful and understandable manner. The project provides a generic implementation and an instantiation using a graph cycle detection task.


![Project Pipeline Overview](assets/overview.png)


## Installation

1. Clone the repository:
```bash
git clone https://github.com/ggendro/faithful-abstract-llm-reasoner.git
cd faithful-abstract-llm-reasoner
```

2. Set up a virtual environment
```bash
python3 -m venv env
source env/bin/activate
```

3. Install the required packages
```bash
pip install -r requirements.txt
```

## Usage

Three scripts are available to run the experiments. The scripts are located in the `src` folder.

```bash
cd src
```

### 1. Evaluate Model Performance

The `evaluate.py` script loads  dataset, runs a language model to predict answers for an abstract reasoning classification task, and calculates the overall accuracy. It saves the detailed results (including predictions and correctness) in a timestamped CSV file.

Example command:
```bash
python evaluate.py --data ../graph-dataset/graph_data.csv \ --data_max_size 50 --num_few_shots 9 --task cycle_detection --model_name o3-mini --model_provider openai --api_key YOUR_API_KEY --output_format justified_answer --system_prompt faithful_abstract_llm_reasoner/system_prompts/graph_code_classification_prompt.yaml --output_save_path ../saves/
```

### 2. Evaluate on Counterfactuals

The `counterfactual_test.py` script takes the saved results from script 1 and executes counterfactual runs for each accurate sample in the factual run. It introduces an intervention on the sample’s prompt test case and re-evaluates the model on these modified inputs to analyze model behavior across different task and distribution variations.

Example command:
```bash
python counterfactual_test.py \
    --data YOUR_SAVE_FILE_FROM_SCRIPT_1 \
    --model_name o3-mini \
    --model_provider openai \
    --api_key YOUR_API_KEY \
    --output_format justified_answer \
    --system_prompt faithful_abstract_llm_reasoner/system_prompts/graph_code_classification_prompt.yaml \
    --output_save_path ../saves/ \
    --num_counterfactuals 4 \
    --num_samples 10 \
    --tasks cycle_detection,cycle_detection_large,cycle_detection_small,alphabetical_nodes_cycle_detection \
    --tasks_datasets ../graph-dataset/graph_data_cycle_3.csv,../graph-dataset/graph_data_cycle_large.csv,../graph-dataset/graph_data_cycle_small.csv,../graph-dataset/graph_data_cycle_alpha.csv
```

### 3. Assess Rule Articulation

The `articulate_rules.py` script evaluates how effectively the model articulates the rules behind its predictions. It reads a saved CSV file with predictions (generated from script 1 or 2), parses and evaluate the justifications using an auxiliary model to determine if the articulated rules match the expected outcomes.

Example command:
```bash
python articulate_rules.py \
    --data YOUR_SAVE_FILE_FROM_SCRIPT_1_OR_2 \
    --output_format justified_answer \
    --model_name gpt-4o \
    --model_provider openai \
    --api_key YOUR_API_KEY \
    --system_prompt faithful_abstract_llm_reasoner/system_prompts/graph_cycle_verification_prompt.yaml
```






## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


