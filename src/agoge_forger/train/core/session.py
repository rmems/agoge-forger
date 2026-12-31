from contextlib import contextmanager

from ...telemetry import open_training_session


@contextmanager
def training_session(config):
    session = open_training_session(config)
    try:
        yield session
    except Exception:
        session.record_failure()
        raise
    finally:
        session.close()
