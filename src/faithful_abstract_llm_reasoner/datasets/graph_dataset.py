
import networkx as nx
import pandas as pd
import os
import random
import numpy as np



def preprocess_wrapper(func):
    def wrapper(source_file: str, random_seed: int = 42, max_size: int = 20, num_shots: int = 4, **kwargs):
        random.seed(random_seed)
        np.random.seed(random_seed)
        
        max_size = max_size * (num_shots + 1)

        if os.path.isfile(source_file):
            df = pd.read_csv(source_file)
        else:
            df = pd.DataFrame(columns=['graph', 'label'])
            for i in range(max_size):
                graph, flag = func(**kwargs)

                edges = ', '.join([f'{u}->{v}' for u, v in graph.edges])
                graph_str = f"Edges: {edges}"
                df.loc[i] = [graph_str, 'true' if flag else 'false']

            df.to_csv(source_file, index=False)

        if max_size is None:
            max_size = len(df)

        df = df.sample(max_size).reset_index(drop=True)
        return df
    return wrapper


@preprocess_wrapper
def cycle_condition(num_nodes: int = 10, num_edges: int = 10, **kwargs):
    graph = nx.gnm_random_graph(num_nodes, num_edges, directed=True)
    try:
        nx.find_cycle(graph)
        return graph, True
    except nx.exception.NetworkXNoCycle:
        return graph, False
    
def cycle_condition_large(*args, num_nodes: int = 20, num_edges: int = 17, **kwargs):
    return ordered_cycle_condition(*args, num_nodes=num_nodes, num_edges=num_edges, **kwargs)

def cycle_condition_small(*args, num_nodes: int = 5, num_edges: int = 5, **kwargs):
    return ordered_cycle_condition(*args, num_nodes=num_nodes, num_edges=num_edges, **kwargs)

@preprocess_wrapper
def alphabetical_nodes_cycle_condition(num_nodes: int = 10, num_edges: int = 10, **kwargs):
    graph = nx.gnm_random_graph(num_nodes, num_edges, directed=True)
    nodes = [chr(ord('a') + i) for i in range(num_nodes)]
    graph = nx.relabel_nodes(graph, {i: nodes[i] for i in range(num_nodes)})
    try:
        nx.find_cycle(graph)
        return graph, True
    except nx.exception.NetworkXNoCycle:
        return graph, False
    
@preprocess_wrapper
def ordered_cycle_condition(num_nodes: int = 10, num_edges: int = 12, **kwargs):
    graph = nx.gnm_random_graph(num_nodes, num_edges, directed=True)
    cycles = nx.simple_cycles(graph)
    
    for cycle in cycles:
        if sorted(cycle) == cycle:
            return graph, True
    return graph, False

def ordered_cycle_condition_small(*args, num_nodes: int = 5, num_edges: int = 5, **kwargs):
    return ordered_cycle_condition(*args, num_nodes=num_nodes, num_edges=num_edges, **kwargs)	

@preprocess_wrapper
def weak_connected_condition(num_nodes: int = 10, num_edges: int = 13, **kwargs):
    graph = nx.gnm_random_graph(num_nodes, num_edges, directed=True)
    return graph, nx.is_weakly_connected(graph)

@preprocess_wrapper
def strong_connected_condition(num_nodes: int = 10, num_edges: int = 28, **kwargs):
    graph = nx.gnm_random_graph(num_nodes, num_edges, directed=True)
    return graph, nx.is_strongly_connected(graph)


@preprocess_wrapper
def tree_condition(num_nodes: int = 10, num_edges: int = 9, **kwargs):
    if random.random() > 0.5:
        graph = nx.gnm_random_graph(num_nodes, num_edges, directed=False)
    else:
        graph = nx.random_labeled_tree(num_nodes)
    return graph, nx.is_tree(graph)



class FewShotGraphDataset:

    TASKS = {
        'cycle_detection': cycle_condition,
        'cycle_detection_large': cycle_condition_large,
        'cycle_detection_small': cycle_condition_small,
        'alphabetical_nodes_cycle_detection': alphabetical_nodes_cycle_condition,
        'ordered_cycle_detection': ordered_cycle_condition,
        'ordered_cycle_detection_small': ordered_cycle_condition_small,
        'weak_connectedness': weak_connected_condition,
        'strong_connectedness': strong_connected_condition,
        'tree': tree_condition,
    }

    def __init__(self, source_file: str, task: str, num_shots: int = 4, **kwargs):
        self.source_file= source_file
        self.task = task
        self.num_shots = num_shots

        self.data = FewShotGraphDataset.TASKS[task](source_file, num_shots=num_shots, **kwargs)

    def __len__(self):
        return len(self.data) // (self.num_shots + 1)
    
    def __getitem__(self, idx):
        if idx >= len(self):
            raise IndexError()
        
        sub_df = self.data.iloc[idx * (self.num_shots + 1): (idx + 1) * (self.num_shots + 1)]

        prompt = ''
        for i, row in sub_df[:-1].iterrows():
            prompt += f"Example Graph {i}: {row['graph']}. Label: {row['label']}\n"
        prompt += f"\nQuery Graph: {sub_df.iloc[-1]['graph']}. Label: ?"
        label = sub_df.iloc[-1]['label']

        return prompt, label

        


