"""One logger for the whole app. Never logs file contents, transcripts or names."""
import logging
import os


def get_logger(name="lipread"):
    log = logging.getLogger(name)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        log.addHandler(handler)
        log.setLevel(os.environ.get("LIPREAD_LOG", "INFO"))
        log.propagate = False
    return log
