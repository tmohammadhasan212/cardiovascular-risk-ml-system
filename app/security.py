"""Opt-in single-operator history access; no credentials in URLs or responses."""

import hmac
from typing import Optional
from fastapi import Depends, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from src.config import settings

bearer=HTTPBearer(auto_error=False,scheme_name='HistoryOperator',description='Operator bearer key for private history and explicit persistence; never use a query parameter.')


def require_history_access(credentials: Optional[HTTPAuthorizationCredentials]=Depends(bearer)):
    if not settings.HISTORY_ENABLED:
        raise HTTPException(status_code=403,detail='History storage and access are disabled.')
    configured=settings.HISTORY_API_KEY
    if configured is None or len(configured.get_secret_value())<32:
        raise HTTPException(status_code=503,detail='History access is not configured.')
    if credentials is None or not hmac.compare_digest(credentials.credentials.encode(),configured.get_secret_value().encode()):
        raise HTTPException(status_code=401,detail='A valid history access key is required.',headers={'WWW-Authenticate':'Bearer'})


def authorize_persistence(persist: bool=Query(False),credentials: Optional[HTTPAuthorizationCredentials]=Depends(bearer)):
    if persist:
        require_history_access(credentials)
