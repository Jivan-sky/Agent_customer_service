"""
日志处理模块
"""
import logging
from logging.handlers import RotatingFileHandler
import os
from utils.path_tool import get_abs_path
from datetime import datetime


# 1.日志保存的根目录
LOG_ROOT = get_abs_path("logs")

# 2.确保日志的目录存在
os.makedirs(LOG_ROOT, exist_ok=True)

# 3.日志的格式配置     error  info  debug  warning
DEFAULT_LOG_FORMAT = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
)

# 滚动日志配置
MAX_LOG_SIZE = 10 * 1024 * 1024   # 10MB
BACKUP_COUNT = 3                   # 保留最近 3 个备份


def get_logger(
        name: str = "agent",
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG,
        log_file=None
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # 避免重复添加Handler
    if logger.handlers:
        return logger

    # 控制台的Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(console_handler)

    # 文件的Handler（带滚动）
    if not log_file:
        # 日志文件存放路径
        log_file = os.path.join(LOG_ROOT, f"{name}.log")

    file_handler = RotatingFileHandler(
        log_file, encoding="utf-8",
        maxBytes=MAX_LOG_SIZE,
        backupCount=BACKUP_COUNT
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)   # 传入格式

    logger.addHandler(file_handler)

    return logger

# 快捷获取日志工具
logger = get_logger()

if __name__ == '__main__':
    logger.info("信息日志")
    logger.error("错误日志")
    logger.debug("调试日志")
    logger.warning("警告日志")
