"""Durable single-operator receipts; payload/response and history commit together."""

import hashlib
import json
from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError, OperationalError
from app.database.models import PredictionReceipt
from app.observability import safe_rollback


def execute_once(db, key, operation, payload, action):
    if key is None:
        return action()
    key_hash = hashlib.sha256(key.encode()).hexdigest()
    request_hash = hashlib.sha256(json.dumps([operation, payload], sort_keys=True,
                                             separators=(',', ':'), allow_nan=False).encode()).hexdigest()

    def replay(receipt):
        if receipt.request_hash != request_hash:
            raise HTTPException(409, 'This request key was already used with different inputs.')
        if receipt.deleted:
            raise HTTPException(410, "The original saved result was deleted. Use a new key for an intentional new save.")
        if receipt.response_json is None:
            raise HTTPException(503, 'Request is not ready. Retry with the same key.', headers={'Retry-After': '2'})
        return json.loads(receipt.response_json)

    try:
        receipt = db.get(PredictionReceipt, key_hash)
        if receipt is not None:
            return replay(receipt)
        receipt = PredictionReceipt(key_hash=key_hash, request_hash=request_hash)
        db.add(receipt)
        try:
            db.flush()  # Unique key serializes concurrent writers across processes.
        except IntegrityError:
            safe_rollback(db)
            winner = db.get(PredictionReceipt, key_hash)
            if winner is None:
                raise HTTPException(503, 'Retry with the same request key.', headers={'Retry-After': '2'})
            return replay(winner)
        result = action()  # Must flush only; no intermediate commits.
        receipt.response_json = json.dumps(result, allow_nan=False)
        receipt.record_ids = json.dumps([row["id"] for row in (result if isinstance(result, list) else [result])])
        db.commit()
        return result
    except OperationalError:
        safe_rollback(db)
        raise HTTPException(503, 'Storage is busy. Retry with the same request key.', headers={'Retry-After': '2'}) from None
    except Exception:
        safe_rollback(db)
        raise
