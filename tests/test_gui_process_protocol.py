"""The result of the computing process stays read-only on every supported Python (kkvim_gui.backend.process).

``Connection.send`` pickles with the default protocol: 4 on Python 3.13, 5 on 3.14. NumPy keeps the read-only flag of an array
(RunOutcome fields, ``frozen_copy``) only with protocol 5, so on 3.13 the GUI received a writeable result field. The process now
sends with protocol 5 explicitly. Qt-free: runs in the CI matrix without the ``gui`` extra.
"""

import dataclasses
from multiprocessing.reduction import ForkingPickler

import numpy as np

from kkvim_gui.backend import kkvim_adapter, process
from kkvim_gui.backend.outcome import frozen_copy


@dataclasses.dataclass(frozen=True)
class _Outcome:
    w: np.ndarray
    timing: dict | None = None


class _Connection:
    def __init__(self):
        self.sent, self.closed = [], False

    def send(self, obj):  # the default-protocol path must not be used
        raise AssertionError("Connection.send (default pickle protocol) used")

    def send_bytes(self, data):
        self.sent.append(bytes(data))

    def close(self):
        self.closed = True


def test_encoded_message_keeps_read_only_arrays():
    w = frozen_copy(np.arange(12.0).reshape(3, 4))
    kind, got = ForkingPickler.loads(process.encode((process.OK, _Outcome(w))))
    assert kind == process.OK and np.array_equal(got.w, w) and not got.w.flags.writeable


def test_default_protocol_4_loses_the_flag():
    """The mechanism of the defect (independent of the running Python): protocol 4 gives a writeable array."""
    w = frozen_copy(np.ones((2, 2)))
    assert ForkingPickler.loads(ForkingPickler.dumps(w, protocol=4)).flags.writeable
    assert not ForkingPickler.loads(ForkingPickler.dumps(w, protocol=5)).flags.writeable


def test_compute_sends_protocol_5(monkeypatch):
    w = frozen_copy(np.linspace(0.0, 1.0, 9).reshape(3, 3))
    monkeypatch.setattr(kkvim_adapter, "execute", lambda request: _Outcome(w))
    conn = _Connection()
    process.compute(object(), conn)
    assert conn.closed and len(conn.sent) == 1
    kind, got = ForkingPickler.loads(conn.sent[0])
    assert kind == process.OK and set(got.timing) == {"import_s", "solver_s"}
    assert np.array_equal(got.w, w) and not got.w.flags.writeable
