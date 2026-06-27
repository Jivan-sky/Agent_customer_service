from functools import partial

from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger


def _load_prompt(config_key: str) -> str:
    """通用提示词加载器"""
    try:
        path = get_abs_path(prompts_conf[config_key])
    except KeyError:
        logger.error(f"[_load_prompt] 在yaml配置项中没有 {config_key} 配置项")
        raise

    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"[_load_prompt] 解析提示词出错，{str(e)}")
        raise


load_system_prompts = partial(_load_prompt, "main_prompt_path")
load_rag_prompt = partial(_load_prompt, "rag_summarize_prompt_path")
load_report_prompts = partial(_load_prompt, "report_prompt_path")


if __name__ == '__main__':
    print(load_report_prompts())
