import io
import logging
import threading

import pytest
from cluster_representation import progress


def test_progress_flushes_before_completion_and_heartbeats():
    seen = threading.Event()
    class Handler(logging.StreamHandler):
        def emit(self, record):
            super().emit(record)
            if "Still running" in record.getMessage():
                seen.set()
    output = io.StringIO()
    handler = Handler(output)
    progress.logger.addHandler(handler)
    old_level = progress.logger.level
    progress.logger.setLevel(logging.INFO)
    try:
        with progress.operation("fit run=test", interval=0.01):
            assert "START fit run=test" in output.getvalue()
            assert "DONE" not in output.getvalue()
            assert seen.wait(1)
        assert "DONE fit run=test" in output.getvalue()
        assert "elapsed" in output.getvalue()
        with pytest.raises(ValueError):
            with progress.operation("run=test scenario=gdpr_10"):
                raise ValueError("bad candidate")
        assert "FAILED run=test scenario=gdpr_10" in output.getvalue()
    finally:
        progress.logger.removeHandler(handler)
        progress.logger.setLevel(old_level)
