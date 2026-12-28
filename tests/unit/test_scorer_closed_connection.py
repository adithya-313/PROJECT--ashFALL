# File: tests/unit/test_scorer_closed_connection.py
# Purpose: Level 24a: the account scorer survives a connection that the model server closed while nobody used it.
"""
The scorer keeps one connection to the model server open. After a quiet time the other side gives it up. On the
author's laptop Docker's network stands in between, and there the connection still looks open: it is only dropped when
the next request arrives. A small real server repeats that here, because the fault lies in how a connection behaves.
"""

import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from geventhttpclient.response import HTTPConnectionClosed

from features.day_close import TritonAccountScorer

pytestmark = pytest.mark.anyio


def model_answer(probability: float) -> bytes:
    """An HTTP answer in Triton's format for one row."""
    output = {"name": "probabilities", "datatype": "FP32", "shape": [1, 2], "data": [1 - probability, probability]}
    body = json.dumps({"model_name": "mule_account", "model_version": "1", "outputs": [output]}).encode()
    head = f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    return head.encode() + body


@contextmanager
def model_server(answers_per_connection: int) -> Iterator[tuple[str, list[int]]]:
    """
    A server that answers this many requests per connection, then takes one more request and drops the connection
    without an answer. Yields its address and a list with one entry per connection it accepted.
    """
    listener = socket.create_server(("127.0.0.1", 0))
    connections: list[int] = []

    def serve() -> None:
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return  # The test is over and closed the listener.
            connections.append(len(connections) + 1)
            with connection:
                for _ in range(answers_per_connection):
                    connection.recv(65536)
                    connection.sendall(model_answer(0.25))
                connection.recv(65536)

    threading.Thread(target=serve, daemon=True).start()
    try:
        yield f"127.0.0.1:{listener.getsockname()[1]}", connections
    finally:
        listener.close()


async def test_a_connection_closed_while_idle_costs_one_more_try_and_no_score() -> None:
    with model_server(answers_per_connection=1) as (address, connections):
        scorer = TritonAccountScorer(address)
        assert await scorer.score([[1.0]]) == [0.25]
        assert await scorer.score([[1.0]]) == [0.25], "the first connection was dropped at this request"
        assert connections == [1, 2]


async def test_a_server_that_never_answers_is_an_error_after_two_tries() -> None:
    with model_server(answers_per_connection=0) as (address, connections):
        with pytest.raises((HTTPConnectionClosed, ConnectionError)):
            await TritonAccountScorer(address).score([[1.0]])
        assert connections == [1, 2], "one more try, not an endless loop"


async def test_every_call_uses_the_connection_from_the_thread_that_opened_it() -> None:
    """Keeps other threads busy, so that a scorer without a thread of its own would be handed a different one."""
    with model_server(answers_per_connection=50) as (address, connections):
        scorer = TritonAccountScorer(address)
        for _ in range(4):
            assert await scorer.score([[1.0]]) == [0.25]
            asyncio.get_running_loop().run_in_executor(None, time.sleep, 0.5)
        assert connections == [1], "one connection serves every call"
