import logging
import sys

# 统一日志格式
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# 需要抑制的第三方 logger
_NOISY_LOGGERS = [
    "httpx",
    "httpcore",
    "openai",
    "e2b",
    "e2b.api",
    "e2b.api.client_sync",
]


def setup_logging(level=logging.INFO):
    """项目级日志配置，应在入口脚本最早处调用一次。"""
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """获取 logger 的统一入口。"""
    return logging.getLogger(name)
