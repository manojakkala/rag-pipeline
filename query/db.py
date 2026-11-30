"""Shared Postgres connection pool — reused across calls instead of reconnecting every time.
`register_vector` runs on each new connection so pgvector types work everywhere."""
import os

from dotenv import load_dotenv
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

load_dotenv(".env.local")

pool = ConnectionPool(
    os.environ["DATABASE_URL"],
    min_size=1, max_size=5,
    configure=register_vector,
    # Neon suspends after ~5 idle minutes and closes our connections. Tested: after 7 idle minutes
    # the next TWO requests failed with "SSL connection has been closed unexpectedly". So we check
    # each connection when it's handed out (a dead one is silently replaced) ...
    check=ConnectionPool.check_connection,
    # ... and retire extra connections before Neon's idle cutoff.
    max_idle=240,
    open=True,
)
