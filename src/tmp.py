#%%

from src.utils import logger as log

logger = log.LOGGER

config = log.CONFIG

#%%
logger.info("hello world")
logger.info("variables de configuracion:\n%s", config)

config.paths.data.raw

#%%
import logging
import sys

from src.utils.logger import log_event

# logger = logging.getLogger(__name__)
logging.getLogger(__name__)
if not logger.handlers:
    _console_handler = logging.StreamHandler()
    _console_formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    _console_handler.setFormatter(_console_formatter)
    logger.addHandler(_console_handler)
    logger.setLevel(logging.INFO)

#%%

logger.info("Python %s on %s", sys.version, sys.platform)
log_event(logging.INFO, "This is a log event with structured data")
