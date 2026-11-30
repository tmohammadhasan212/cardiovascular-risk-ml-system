"""Log only controlled event identifiers and exception classes, never payloads."""

from contextvars import ContextVar
import json
import logging

request_id = ContextVar('request_id', default=None)
logger = logging.getLogger('cardio.runtime')


def record_error(event, error):
    logger.error(json.dumps({'event': event, 'error_type': type(error).__name__,
                             'request_id': request_id.get()}))


def safe_rollback(db):
    try:
        db.rollback()
    except Exception as exc:
        record_error('rollback_failed', exc)
