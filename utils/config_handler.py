"""
yaml
k:v
"""
import yaml
from utils.path_tool import get_abs_path


def _load_config(relative_path: str, encoding: str = "utf-8"):
    with open(get_abs_path(relative_path), "r", encoding=encoding) as f:
        return yaml.safe_load(f)


rag_conf = _load_config("config/rag.yml")
chroma_conf = _load_config("config/chroma.yml")
prompts_conf = _load_config("config/prompts.yml")
agent_conf = _load_config("config/agent.yml")

if __name__ == '__main__':
    print(rag_conf["chat_model_name"])
