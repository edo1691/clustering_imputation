"""Flushed, concise terminal progress without changing experiment results."""
import functools
import logging
import threading
import time
from contextlib import contextmanager

logger = logging.getLogger("cluster_representation")

def configure():
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

def log(message, *args):
    logger.info(message, *args)

@contextmanager
def operation(label, interval=30):
    started = time.perf_counter()
    log("START %s", label)
    stopped = threading.Event()
    def heartbeat():
        while not stopped.wait(interval):
            log("Still running: %s | elapsed %.1fs", label, time.perf_counter() - started)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    except BaseException as exc:
        logger.error("FAILED %s | elapsed %.2fs | %s: %s", label, time.perf_counter()-started, type(exc).__name__, exc)
        raise
    else:
        log("DONE %s | elapsed %.2fs", label, time.perf_counter()-started)
    finally:
        stopped.set()
        thread.join()

def stage(title):
    def decorate(function):
        @functools.wraps(function)
        def wrapped(config, *args, **kwargs):
            method = getattr(config, "model_name", None) or config.model_config.get("name", "")
            label = "run={} method={} | {}".format(config["output"]["run_name"], method, title)
            log(title)
            with operation(label):
                return function(config, *args, **kwargs)
        return wrapped
    return decorate
