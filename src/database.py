from contextlib import contextmanager
from threading import Lock

from psycopg_pool import ConnectionPool

from src.config import settings
from src.performance import stage

_pools = {}
_lock = Lock()


@contextmanager
def connection(background=False):
    key = (settings.database_url, background)
    with _lock:
        pool = _pools.get(key)
        if pool is None:
            pool = _pools[key] = ConnectionPool(
                key[0],
                min_size=0,
                max_size=2 if background else 6,
                timeout=8,
                max_waiting=20,
                max_idle=90,
                open=True,
                kwargs=dict(connect_timeout=5, autocommit=True, prepare_threshold=None),
            )
    with stage("db_acquire"):
        conn = pool.getconn()
    try:
        yield conn
    finally:
        pool.putconn(conn)


def close_pools():
    with _lock:
        for pool in _pools.values():
            pool.close()
        _pools.clear()
