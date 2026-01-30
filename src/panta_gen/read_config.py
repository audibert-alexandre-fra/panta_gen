import yaml


def read_config(filepath: str) -> dict:
    with open(filepath, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)  
    return config