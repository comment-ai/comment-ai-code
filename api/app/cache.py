"""Кэш ответов в Redis. Если Redis не настроен или недоступен — API просто работает без кэша."""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable

log = logging.getLogger(__name__)
TTL = int(os.getenv("CACHE_TTL_SECONDS", "60"))

_redis = None
if os.getenv("REDIS_URL"):
    try:
        import redis

        _redis = redis.Redis.from_url(os.environ["REDIS_URL"], socket_timeout=0.5)
    except Exception as e:  # noqa: BLE001
        log.warning("Redis недоступен, кэш выключен: %s", e)


def cached(key: str, compute: Callable[[], Any]) -> Any:
    if _redis is not None:
        try:
            hit = _redis.get(key)
            if hit is not None:
                return json.loads(hit)
        except Exception as e:  # noqa: BLE001
            log.debug("cache get: %s", e)
    value = compute()
    if _redis is not None:
        try:
            _redis.setex(key, TTL, json.dumps(value, default=str, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001
            log.debug("cache set: %s", e)
    return value
