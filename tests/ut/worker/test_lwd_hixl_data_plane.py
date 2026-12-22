# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU contracts for the LWD HIXL one-sided transfer state machine."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import types
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
VLLM_ROOT = ROOT.parent / "lwd-hixl-vllm"
HIXL_PACKAGE = "vllm_ascend.distributed.lwd_data_plane.hixl"
PROTOCOL_PACKAGE = "lwd_dynamic_membership_under_test"


def _load_protocol() -> Any:
    package_dir = VLLM_ROOT / "vllm/v1/lwd_control/lwd_dynamic_membership"
    for name in ("vllm", "vllm.v1", "vllm.v1.lwd_control"):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules.setdefault(name, package)
    canonical_name = "vllm.v1.lwd_control.lwd_dynamic_membership"
    package = types.ModuleType(canonical_name)
    package.__path__ = [str(package_dir)]
    sys.modules[canonical_name] = package
    sys.modules[PROTOCOL_PACKAGE] = package
    for name in ("lwd_protocol", "lwd_hixl_protocol"):
        fullname = f"{canonical_name}.{name}"
        spec = importlib.util.spec_from_file_location(fullname, package_dir / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[fullname] = module
        sys.modules[f"{PROTOCOL_PACKAGE}.{name}"] = module
        spec.loader.exec_module(module)
    return sys.modules[f"{canonical_name}.lwd_hixl_protocol"]


protocol = _load_protocol()


def _load_module(name: str, filename: str) -> Any:
    for package in (
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.lwd_data_plane",
        HIXL_PACKAGE,
    ):
        module = types.ModuleType(package)
        module.__path__ = [str(ROOT / "vllm_ascend/distributed/lwd_data_plane/hixl")] if package == HIXL_PACKAGE else []
        sys.modules.setdefault(package, module)
    fullname = f"{HIXL_PACKAGE}.{name}"
    spec = importlib.util.spec_from_file_location(fullname, ROOT / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


class _Event:
    def __init__(self, ready: bool = False) -> None:
        self.ready = ready
        self.queries = 0

    def query(self) -> bool:
        self.queries += 1
        return self.ready


class _Engine:
    def __init__(self) -> None:
        self.transfers: list[tuple[str, int, int, int, int]] = []
        self.statuses: dict[int, str] = {}
        self.notices: list[Any] = []

    def submit(self, remote: str, operation: str, local_addr: int, remote_addr: int, length: int) -> int:
        request = len(self.transfers) + 1
        self.transfers.append((operation, request, local_addr, remote_addr, length))
        self.statuses[request] = "WAITING"
        return request

    def status(self, request: int) -> str:
        return self.statuses[request]


def _arena(addr: int) -> protocol.LwdHixlRemoteArena:
    return protocol.LwdHixlRemoteArena(
        "127.0.0.1:18000",
        addr,
        1024,
        protocol.LwdHixlWindow(0, 2, 64),
        protocol.LwdHixlWindow(128, 4, 64),
    )


@dataclass(frozen=True)
class _RuntimeConnectionId:
    edge_id: str = "edge"
    cloud_id: str = "cloud"
    dp_idx: int = 0


def _channel(
    channels: Any,
    role: str,
    channel: str,
    op: str,
    engine: _Engine,
    on_payload: Any = None,
    passive: bool = False,
) -> Any:
    return channels.LwdHixlChannel(
        channels.LwdHixlChannelSpec(
            session="session-a",
            role=role,
            channel=channel,
            op=op,
            local=_arena(4096),
            remote=None if passive else _arena(8192),
        ),
        engine,
        engine.notices.append,
        on_payload=on_payload,
    )


def _notice(channel: str, kind: str, seqno: int, window: int = 0, byte_length: int = 32) -> Any:
    return protocol.LwdHixlTransferNotice(2, "session-a", channel, kind, seqno, window, byte_length)


def test_up_write_waits_for_grant_and_source_visibility() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    copy_ready = _Event()
    channel = _channel(channels, "edge", "UP", "send", engine, lambda transfer: copy_ready)
    transfer = channel.submit(0, 32)

    assert channel.poll() == 0
    assert engine.transfers == []
    channel.handle(_notice("UP", "UP_GRANT", 0))
    channel.poll()
    assert engine.transfers == []

    copy_ready.ready = True
    channel.poll()
    assert engine.transfers[0][0] == "WRITE"
    assert engine.transfers[0][2:] == (4096, 8192, 32)
    assert engine.notices == []
    assert not transfer.event.query()

    engine.statuses[1] = "COMPLETED"
    assert transfer.event.query()
    assert [notice.kind for notice in engine.notices] == ["UP_READY"]


def test_up_receive_stages_before_completing_and_releasing_window() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    visible, staged = _Event(), _Event()
    channel = _channel(
        channels,
        "cloud",
        "UP",
        "recv",
        engine,
        lambda transfer: (visible, staged),
    )
    transfer = channel.submit(0, 32)
    assert [notice.kind for notice in engine.notices] == ["UP_GRANT"]

    channel.handle(_notice("UP", "UP_READY", 0))
    channel.poll()
    assert not transfer.event.query()
    assert not channel.window_available("UP", 0)
    visible.ready = True
    channel.poll()
    assert not transfer.event.query()
    staged.ready = True

    assert transfer.event.query()
    assert channel.window_available("UP", 0)
    with pytest.raises(ValueError, match="session"):
        channel.handle(protocol.LwdHixlTransferNotice(2, "other", "UP", "UP_READY", 1, 1, 32))


def test_conflicting_notice_aborts_channel_and_pending_transfer() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    channel = _channel(channels, "cloud", "UP", "recv", engine)
    transfer = channel.submit(0, 32)
    channel.handle(_notice("UP", "UP_READY", 0))

    with pytest.raises(ValueError, match="conflicting"):
        channel.handle(_notice("UP", "UP_READY", 0, byte_length=64))
    with pytest.raises(RuntimeError, match="conflicting"):
        transfer.event.query()
    with pytest.raises(RuntimeError, match="aborted"):
        channel.submit(1, 32)


def test_completed_transfers_and_late_duplicate_notices_are_bounded() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    channel = _channel(channels, "edge", "UP", "send", engine, lambda transfer: _Event(True))

    for seqno in range(12):
        grant = _notice("UP", "UP_GRANT", seqno, seqno % 2)
        channel.handle(grant)
        transfer = channel.submit(seqno, 32)
        engine.statuses[seqno + 1] = "COMPLETED"
        assert transfer.event.query()
        assert len(channel._transfers) <= 2
        assert len(channel._seen) <= 2
        channel.handle(grant)
        assert not channel._pending


def test_passive_cloud_channels_validate_local_windows_without_remote_arena() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    visible, staged = _Event(True), _Event(True)
    up = _channel(
        channels,
        "cloud",
        "UP",
        "recv",
        engine,
        lambda transfer: (visible, staged),
        passive=True,
    )
    transfer = up.submit(0, 32)
    up.handle(_notice("UP", "UP_READY", 0))
    assert transfer.event.query()
    down = _channel(
        channels,
        "cloud",
        "DOWN",
        "send",
        engine,
        lambda transfer: _Event(True),
        passive=True,
    )
    down.submit(0, 32)
    down.handle(_notice("DOWN", "DOWN_REQUEST", 0))
    assert [notice.kind for notice in engine.notices][-1] == "DOWN_READY"


def test_down_request_before_cloud_send_is_retained() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    channel = _channel(channels, "cloud", "DOWN", "send", engine, lambda transfer: _Event(True))
    channel.handle(_notice("DOWN", "DOWN_REQUEST", 7))
    transfer = channel.submit(7, 32)

    assert transfer.window_id == 3
    assert [notice.kind for notice in engine.notices] == ["DOWN_READY"]
    channel.handle(_notice("DOWN", "DOWN_ACK", 7, 3))
    assert transfer.event.query()


def test_down_ready_before_edge_receive_is_retained() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    channel = _channel(channels, "edge", "DOWN", "recv", engine)
    channel.handle(_notice("DOWN", "DOWN_READY", 9, 1))
    transfer = channel.submit(9, 32, receive_ready=_Event(True))
    channel.poll()

    assert engine.transfers[0][0] == "READ"
    assert engine.transfers[0][2:] == (4288, 8384, 32)
    engine.statuses[1] = "COMPLETED"
    assert transfer.event.query()
    assert [notice.kind for notice in engine.notices] == ["DOWN_REQUEST", "DOWN_ACK"]


def test_down_source_window_stays_busy_until_ack() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    channel = _channel(channels, "cloud", "DOWN", "send", engine, lambda transfer: _Event(True))
    channel.submit(0, 32)
    channel.handle(_notice("DOWN", "DOWN_REQUEST", 0))

    with pytest.raises(RuntimeError, match="window"):
        channel.submit(4, 32)
    channel.handle(_notice("DOWN", "DOWN_ACK", 0))
    channel.submit(4, 32)


def test_read_completion_does_not_skip_receive_visibility() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    visible = _Event()
    channel = _channel(channels, "edge", "DOWN", "recv", engine, lambda transfer: visible)
    transfer = channel.submit(0, 32, receive_ready=_Event(True))
    channel.handle(_notice("DOWN", "DOWN_READY", 0))
    channel.poll()
    engine.statuses[1] = "COMPLETED"
    channel.poll()

    assert not transfer.event.query()
    visible.ready = True
    assert transfer.event.query()
    assert engine.notices[-1].kind == "DOWN_ACK"


def test_failed_transfer_and_cancel_fail_closed() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    channel = _channel(channels, "edge", "UP", "send", engine, lambda transfer: _Event(True))
    channel.handle(_notice("UP", "UP_GRANT", 0))
    transfer = channel.submit(0, 32)
    channel.poll()
    engine.statuses[1] = "FAILED"

    with pytest.raises(RuntimeError, match="FAILED"):
        transfer.event.query()
    with pytest.raises(RuntimeError, match="abort"):
        channel.submit(1, 32)
    channel.cancel(1)
    assert engine.notices[-1].kind == "TRANSFER_CANCEL"


def _load_queue_module() -> Any:
    class _Future:
        def __init__(self, request: Any, handles: list[Any], event: Any, **kwargs: Any) -> None:
            self.request = request
            self.event = event
            self.kwargs = kwargs

    future = types.ModuleType("vllm.distributed.lwd.lwd_transfer_future")
    future.LwdTransferFuture = _Future
    types_mod = types.ModuleType("vllm.distributed.lwd.lwd_types")
    types_mod.ConnectionId = object
    types_mod.LwdChannelType = types.SimpleNamespace(UP="UP", DOWN="DOWN")
    types_mod.LwdLinkError = RuntimeError
    types_mod.LwdTransferRequest = object
    scrambler_name = "vllm.distributed.lwd.lwd_payload_scrambler"
    scrambler_spec = importlib.util.spec_from_file_location(
        scrambler_name,
        VLLM_ROOT / "vllm/distributed/lwd/lwd_payload_scrambler.py",
    )
    assert scrambler_spec is not None and scrambler_spec.loader is not None
    scrambler = importlib.util.module_from_spec(scrambler_spec)
    sys.modules[scrambler_name] = scrambler
    scrambler_spec.loader.exec_module(scrambler)
    support_modules = {
        "torch": types.ModuleType("torch"),
        "vllm.distributed.lwd.lwd_transfer_future": future,
        "vllm.distributed.lwd.lwd_types": types_mod,
        "vllm.logger": types.SimpleNamespace(logger=types.SimpleNamespace(warning=lambda *args: None)),
        "vllm.v1.lwd_comm.data_comm.ucx_channel": types.SimpleNamespace(LwdHostDoneEvent=object),
        "vllm.v1.lwd_observability": types.SimpleNamespace(
            lwd_observability=types.SimpleNamespace(count=lambda *args: None)
        ),
    }
    old_modules = {name: sys.modules.get(name) for name in support_modules}
    sys.modules.update(support_modules)
    base_name = "vllm.distributed.lwd.lwd_transfer_queue"
    base_spec = importlib.util.spec_from_file_location(
        base_name,
        VLLM_ROOT / "vllm/distributed/lwd/lwd_transfer_queue.py",
    )
    assert base_spec is not None and base_spec.loader is not None
    base = importlib.util.module_from_spec(base_spec)
    old_base = sys.modules.get(base_name)
    sys.modules[base_name] = base
    try:
        base_spec.loader.exec_module(base)
        return _load_module(
            "lwd_hixl_transfer_queue",
            "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_transfer_queue.py",
        )
    finally:
        for name, old in old_modules.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
        if old_base is None:
            sys.modules.pop(base_name, None)
        else:
            sys.modules[base_name] = old_base


class _QueueEvent:
    def __init__(self, ready: bool = False) -> None:
        self.ready = ready

    def record(self) -> None:
        self.ready = True

    def query(self) -> bool:
        return self.ready


class _QueueStream:
    def __init__(self) -> None:
        self.entered = 0
        self.waited_events: list[Any] = []

    def __enter__(self) -> _QueueStream:
        self.entered += 1
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def wait_event(self, event: Any) -> None:
        self.waited_events.append(event)


class _QueueTensor:
    def __init__(self, addr: int, nbytes: int) -> None:
        self.addr = addr
        self.nbytes = nbytes
        self.copies: list[Any] = []

    def data_ptr(self) -> int:
        return self.addr

    def detach(self) -> _QueueTensor:
        return self

    def clone(self) -> _QueueTensor:
        return _QueueTensor(self.addr, self.nbytes)

    def numel(self) -> int:
        return self.nbytes // 2

    def narrow(self, dim: int, offset: int, length: int) -> _QueueTensor:
        return _QueueTensor(self.addr + offset, length)

    def view(self, dtype: Any) -> _QueueTensor:
        return self

    def __getitem__(self, key: slice) -> _QueueTensor:
        start, stop = key.start, key.stop
        assert start is not None and stop is not None
        return _QueueTensor(self.addr + start * 2, (stop - start) * 2)

    def copy_(self, source: Any, non_blocking: bool = False) -> None:
        self.copies.append(source)


def _queue_npu() -> tuple[Any, _QueueStream, list[_QueueStream]]:
    producer = _QueueStream()
    created: list[_QueueStream] = []

    def new_stream() -> _QueueStream:
        stream = _QueueStream()
        created.append(stream)
        return stream

    npu = types.SimpleNamespace(
        Stream=new_stream,
        Event=_QueueEvent,
        current_stream=lambda: producer,
        stream=lambda selected: selected,
    )
    return types.SimpleNamespace(npu=npu, bfloat16="bf16", int64="int64"), producer, created


@dataclass
class _QueueSendRequest:
    channel: Any
    tensor: Any
    op: str = "send"
    num_elements: int = 4
    seqno: int = 0
    aux_tensor: Any = None
    aux_num_elements: int = 0
    aux_dtype: Any = None
    recv_buffer: Any = None
    recv_buffer_ready_event: Any = None
    stage_segments: Any = None


def _queue_for(queues: Any, role: str, channel_name: str, op: str) -> tuple[Any, Any, _Engine]:
    engine = _Engine()
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    channel = _channel(channels, role, channel_name, op, engine)
    arena_module = _load_module("lwd_hixl_arena", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_arena.py")
    peer = types.SimpleNamespace(
        channel=lambda channel_type, operation: channel,
        arena=arena_module.LwdHixlDeviceArena(_QueueTensor(4096, 1024), _arena(4096)),
    )
    return queues.LwdHixlTransferQueue(_RuntimeConnectionId(), channel_name, op, peer), channel, engine


def test_concurrent_completion_queries_bind_payload_only_once() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")

    class _BlockingEngine(_Engine):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()

        def status(self, request: int) -> str:
            if self.statuses[request] == "COMPLETED" and not self.release.is_set():
                self.entered.set()
                assert self.release.wait(2.0)
            return super().status(request)

    engine = _BlockingEngine()
    channel = _channel(channels, "edge", "DOWN", "recv", engine)
    channel.handle(_notice("DOWN", "DOWN_READY", 0))
    payload_calls = []
    transfer = channel.submit(
        0,
        32,
        receive_ready=_Event(True),
        on_payload=lambda current: payload_calls.append(current.seqno) or _Event(True),
    )
    engine.statuses[1] = "COMPLETED"
    first = threading.Thread(target=transfer.event.query)
    second = threading.Thread(target=transfer.event.query)
    first.start()
    assert engine.entered.wait(1.0)
    second.start()
    engine.release.set()
    first.join(2.0)
    second.join(2.0)

    assert not first.is_alive() and not second.is_alive()
    assert payload_calls == [0]


def test_hixl_completion_event_is_cpu_only() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    channel = _channel(channels, "edge", "UP", "send", _Engine())

    transfer = channel.submit(0, 32)

    assert transfer.event.is_host_event is True


def test_queue_abort_reaches_channel_and_unbound_staged_event() -> None:
    queues = _load_queue_module()
    queues.torch, _producer, _streams = _queue_npu()
    queue, _channel, _engine = _queue_for(queues, "cloud", "UP", "recv")
    request = types.SimpleNamespace(
        seqno=0,
        num_elements=4,
        aux_num_elements=0,
        aux_dtype=None,
        recv_buffer=None,
        recv_buffer_ready_event=None,
        stage_segments=[],
    )
    result = queue._execute(request, None)

    queue.abort(RuntimeError("peer removed"))

    with pytest.raises(RuntimeError, match="peer removed"):
        result.event.query()
    with pytest.raises(RuntimeError, match="peer removed"):
        result.kwargs["staged_event"].query()


def test_queue_releases_never_bound_staging_after_link_fence() -> None:
    queues = _load_queue_module()
    queues.torch, _producer, _streams = _queue_npu()
    queue, channel, _engine = _queue_for(queues, "cloud", "UP", "recv")
    request = types.SimpleNamespace(
        seqno=0,
        num_elements=4,
        aux_num_elements=0,
        aux_dtype=None,
        recv_buffer=None,
        recv_buffer_ready_event=None,
        stage_segments=[],
    )
    result = queue._execute(request, None)

    channel._fail(RuntimeError("peer disconnected"), link_fenced=True)
    queue.abort(RuntimeError("peer removed"))

    assert result.kwargs["staged_event"].query()
    with pytest.raises(RuntimeError, match="peer removed"):
        result.event.query()


def test_queue_rejects_a_mismatched_receive_buffer_before_requesting_read() -> None:
    queues = _load_queue_module()
    queues.torch, _producer, _streams = _queue_npu()
    queue, _channel, engine = _queue_for(queues, "edge", "DOWN", "recv")
    request = types.SimpleNamespace(
        seqno=0,
        num_elements=4,
        aux_num_elements=0,
        aux_dtype=None,
        recv_buffer=_QueueTensor(20000, 6),
        recv_buffer_ready_event=_QueueEvent(True),
        stage_segments=None,
    )

    with pytest.raises(ValueError, match="recv_buffer"):
        queue._execute(request, None)

    assert engine.notices == []
    assert engine.transfers == []


def test_queue_send_uses_shared_snapshot_and_scramble(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queues = _load_queue_module()
    queues.torch, _producer, _streams = _queue_npu()
    queue, _channel, _engine = _queue_for(queues, "edge", "UP", "send")
    scrambled: list[tuple[Any, int]] = []
    scrambler = types.SimpleNamespace(
        seed_for=lambda **kwargs: 23,
        scramble=lambda tensor, seed: scrambled.append((tensor, seed)),
    )
    scrambler_module = sys.modules["vllm.distributed.lwd.lwd_payload_scrambler"]
    monkeypatch.setattr(scrambler_module, "lwd_payload_scrambler_initialized", lambda: True)
    monkeypatch.setattr(scrambler_module, "lwd_get_payload_scrambler", lambda: scrambler)
    source = _QueueTensor(10000, 8)
    request = _QueueSendRequest(
        channel=types.SimpleNamespace(name="UP", value="lwd_up"),
        tensor=source,
    )

    result = queue.submit(request)

    snapshot = result.kwargs["keepalive"][0]
    assert snapshot is not source
    assert scrambled == [(snapshot, 23)]


def test_queue_receive_descrambles_before_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queues = _load_queue_module()
    queues.torch, _producer, _streams = _queue_npu()
    queue, channel, _engine = _queue_for(queues, "cloud", "UP", "recv")
    payload = queue._peer.arena.payload("UP", 0, num_elements=4, dtype="bf16")
    host = _QueueTensor(0, 4)
    request = types.SimpleNamespace(
        seqno=0,
        num_elements=4,
        aux_num_elements=0,
        aux_dtype=None,
        recv_buffer=payload.tensor,
        recv_buffer_ready_event=None,
        stage_segments=[(host, 0, 2)],
    )
    monkeypatch.setattr(queues, "lwd_scramble_seed_for", lambda req: 17, raising=False)
    descrambled: list[tuple[Any, int]] = []

    def descramble(tensor: Any, seed: int) -> None:
        assert host.copies == []
        descrambled.append((tensor, seed))

    monkeypatch.setattr(
        sys.modules["vllm.distributed.lwd.lwd_payload_scrambler"],
        "lwd_get_payload_scrambler",
        lambda: types.SimpleNamespace(descramble=descramble),
    )

    result = queue._execute(request, None)
    channel.handle(_notice("UP", "UP_READY", 0, byte_length=8))

    assert result.event.query()
    assert len(descrambled) == 1
    assert descrambled[0][0].data_ptr() == payload.tensor.data_ptr()
    assert descrambled[0][1] == 17
    assert host.copies


def test_queue_cloud_up_binds_receive_visibility_and_d2h() -> None:
    queues = _load_queue_module()
    queues.torch, _producer, streams = _queue_npu()
    queue, channel, _engine = _queue_for(queues, "cloud", "UP", "recv")
    payload = queue._peer.arena.payload("UP", 0, num_elements=4, dtype="bf16")
    ready = _QueueEvent(True)
    host = _QueueTensor(0, 4)
    request = types.SimpleNamespace(
        seqno=0,
        num_elements=4,
        aux_num_elements=0,
        aux_dtype=None,
        recv_buffer=payload.tensor,
        recv_buffer_ready_event=ready,
        stage_segments=[(host, 1, 2)],
    )

    result = queue._execute(request, None)
    assert not result.kwargs["staged_event"].query()
    channel.handle(_notice("UP", "UP_READY", 0, byte_length=8))

    assert result.event.query()
    assert host.copies[0].addr == payload.tensor.addr + 2
    assert result.kwargs["staged_event"].query()
    assert result.event.query()
    assert channel.window_available("UP", 0)
    assert streams[0].waited_events == [ready]
    assert streams[1].waited_events[0].query()


def test_queue_edge_down_reads_and_copies_to_the_requested_buffer() -> None:
    queues = _load_queue_module()
    queues.torch, _producer, streams = _queue_npu()
    queue, channel, engine = _queue_for(queues, "edge", "DOWN", "recv")
    destination = _QueueTensor(20000, 8)
    ready = _QueueEvent(True)
    request = types.SimpleNamespace(
        seqno=0,
        num_elements=4,
        aux_num_elements=0,
        aux_dtype=None,
        recv_buffer=destination,
        recv_buffer_ready_event=ready,
        stage_segments=None,
    )

    result = queue._execute(request, None)
    channel.handle(_notice("DOWN", "DOWN_READY", 0, byte_length=8))
    assert engine.transfers[0][0] == "READ"
    engine.statuses[1] = "COMPLETED"

    assert result.event.query()
    assert result.kwargs["tensor"] is destination
    assert destination.copies[0].addr == 4224
    assert [notice.kind for notice in engine.notices] == ["DOWN_REQUEST", "DOWN_ACK"]
    assert streams[0].waited_events == [ready]


def test_queue_packs_send_and_emits_exactly_one_hixl_write() -> None:
    queues = _load_queue_module()

    class _EventNpu:
        def __init__(self) -> None:
            self.ready = False

        def record(self) -> None:
            self.ready = True

        def query(self) -> bool:
            return self.ready

    class _Stream:
        def __init__(self) -> None:
            self.entered = 0

        def __enter__(self) -> _Stream:
            self.entered += 1
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def wait_stream(self, other: Any) -> None:
            pass

        def wait_event(self, event: Any) -> None:
            pass

    class _Tensor:
        def __init__(self, addr: int, nbytes: int) -> None:
            self.addr = addr
            self.nbytes = nbytes
            self.copies: list[Any] = []

        def data_ptr(self) -> int:
            return self.addr

        def detach(self) -> _Tensor:
            return self

        def clone(self) -> _Tensor:
            return _Tensor(self.addr, self.nbytes)

        def narrow(self, dim: int, offset: int, length: int) -> _Tensor:
            return _Tensor(self.addr + offset, length)

        def view(self, dtype: Any) -> _Tensor:
            return self

        def copy_(self, source: Any, non_blocking: bool = False) -> None:
            self.copies.append(source)

    stream = _Stream()
    producer_stream = _Stream()
    npu = types.SimpleNamespace(
        Stream=lambda: stream,
        Event=_EventNpu,
        current_stream=lambda: producer_stream,
        stream=lambda selected: selected,
    )
    queues.torch = types.SimpleNamespace(npu=npu, bfloat16="bf16", int64="int64")
    engine = _Engine()
    channel = _channel(
        _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py"),
        "edge",
        "UP",
        "send",
        engine,
    )
    arena_module = _load_module("lwd_hixl_arena", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_arena.py")
    peer = types.SimpleNamespace(
        channel=lambda channel_type, op: channel,
        arena=arena_module.LwdHixlDeviceArena(_Tensor(4096, 1024), _arena(4096)),
    )
    queue = queues.LwdHixlTransferQueue(_RuntimeConnectionId(), "UP", "send", peer)
    request = types.SimpleNamespace(
        seqno=0,
        num_elements=4,
        tensor=_Tensor(10000, 8),
        aux_num_elements=3,
        aux_dtype="int64",
        aux_tensor=_Tensor(11000, 24),
        recv_buffer=None,
        recv_buffer_ready_event=None,
        stage_segments=None,
    )

    future_result = queue._execute(request, None)
    channel.handle(_notice("UP", "UP_GRANT", 0))

    assert len(engine.transfers) == 1
    assert engine.transfers[0][0] == "WRITE"
    assert engine.transfers[0][-1] == 32
    assert len(future_result.kwargs["keepalive"]) == 2
    assert future_result.kwargs["tensor"] is None
    assert producer_stream.entered == 1
    assert stream.entered == 0


def test_channel_binds_payload_callback_to_each_transfer() -> None:
    channels = _load_module("lwd_hixl_channels", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_channels.py")
    engine = _Engine()
    calls: list[int] = []

    def payload(seqno: int) -> Any:
        def bind(transfer: Any) -> tuple[_Event, _Event]:
            calls.append(seqno)
            return _Event(True), _Event(True)

        return bind

    channel = _channel(channels, "cloud", "UP", "recv", engine)
    first = channel.submit(0, 32, on_payload=payload(0))
    second = channel.submit(1, 32, on_payload=payload(1))
    channel.handle(_notice("UP", "UP_READY", 0))

    assert calls == [0]
    assert first.event.query()
    assert not second.event.query()


def test_device_arena_packs_main_and_aux_into_one_window() -> None:
    arena_module = _load_module("lwd_hixl_arena", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_arena.py")

    class _Buffer:
        def __init__(self, nbytes: int, addr: int) -> None:
            self.nbytes = nbytes
            self.addr = addr

        def data_ptr(self) -> int:
            return self.addr

        def narrow(self, dim: int, offset: int, length: int) -> _Buffer:
            assert dim == 0
            return _Buffer(length, self.addr + offset)

        def view(self, dtype: str) -> _Buffer:
            return _Buffer(self.nbytes, self.addr)

    arena = arena_module.LwdHixlDeviceArena(_Buffer(1024, 4096), _arena(4096))
    payload = arena.payload("UP", 1, num_elements=4, dtype="bf16", aux_num_elements=3, aux_dtype="int64")

    assert payload.byte_length == 32
    assert (payload.tensor.addr, payload.tensor.nbytes) == (4160, 8)
    assert (payload.aux_tensor.addr, payload.aux_tensor.nbytes) == (4168, 24)


def test_engine_wrapper_uses_real_binding_shapes_and_device_memory() -> None:
    binding = types.ModuleType("hixl")
    binding.SUCCESS = 0
    binding.OPTION_AUTO_CONNECT = "AutoConnect"
    binding.OPTION_BUFFER_POOL = "BufferPool"
    binding.OPTION_GLOBAL_RESOURCE_CONFIG = "GlobalResourceConfig"
    binding.OPTION_RDMA_TRAFFIC_CLASS = "TrafficClass"
    binding.OPTION_RDMA_SERVICE_LEVEL = "ServiceLevel"
    binding.MemType = types.SimpleNamespace(MEM_DEVICE=0)
    binding.TransferOp = types.SimpleNamespace(READ=0, WRITE=1)
    binding.TransferStatus = types.SimpleNamespace(WAITING=0, COMPLETED=1, TIMEOUT=2, FAILED=3)
    binding.AsyncConnectStatus = types.SimpleNamespace(
        NOT_CONNECT=0,
        CONNECT_PENDING=1,
        CONNECTING=2,
        CONNECTED=3,
        CONNECT_FAILED=4,
        DISCONNECT_PENDING=5,
        DISCONNECTING=6,
    )
    binding.MemDesc = lambda addr, len: (addr, len)
    binding.NotifyDesc = lambda name, notify_msg: types.SimpleNamespace(name=name, notify_msg=notify_msg)
    binding.TransferOpDesc = lambda local_addr, remote_addr, len: (
        local_addr,
        remote_addr,
        len,
    )

    class _BindingEngine:
        def initialize(self, local_engine: str, options: dict[str, str]) -> int:
            self.initialized = (local_engine, options)
            return 0

        def register_mem(self, desc: tuple[int, int], kind: int) -> tuple[int, int]:
            self.registered = (desc, kind)
            return 0, 1

        def connect(self, remote: str, timeout_in_millis: int) -> int:
            self.connected = remote
            return 0

        def connect_async(self, remote: str, timeout_in_millis: int) -> int:
            self.async_remote = remote
            return 0

        def get_async_connect_status(self, remote: str) -> tuple[int, int]:
            return 0, 3

        def send_notify(self, remote: str, notify: Any, timeout_in_millis: int) -> int:
            self.sent_notify = (remote, notify)
            return 0

        def get_notifies(self) -> tuple[int, list[Any]]:
            return 0, [types.SimpleNamespace(name="127.0.0.1:-1", notify_msg="lwd-hixl-a")]

        def disconnect(self, remote: str, timeout_in_millis: int) -> int:
            self.disconnected = remote
            return 0

        def transfer_async(self, remote: str, operation: int, descs: list[Any]) -> tuple[int, int]:
            self.transferred = (remote, operation, descs)
            return 0, 4

        def get_transfer_status(self, request: int) -> tuple[int, int]:
            return 0, 1

        def finalize(self) -> None:
            self.finalized = True

    binding.Hixl = _BindingEngine
    sys.modules["hixl"] = binding
    engines = _load_module("lwd_hixl_engine", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_engine.py")
    engine = engines.LwdHixlEngine(
        engines.LwdHixlEngineConfig(role="edge", addr="127.0.0.1", port=18000, traffic_class=136, service_level=4)
    )
    engine.initialize()
    assert engine._engine.initialized[0] == "127.0.0.1"
    options = engine._engine.initialized[1]
    assert options["AutoConnect"] == "0"
    assert options["BufferPool"] == "0:0"
    assert json.loads(options["GlobalResourceConfig"])["comm_resource_config.protocol_desc"] == ["roce:host"]

    engine.register_arena(4096, 1024)
    assert engine._engine.registered == ((4096, 1024), 0)
    engine.connect("127.0.0.1:18000", 5.0)
    engine.connect_async("127.0.0.1:18000", 5.0)
    assert engine.connect_status("127.0.0.1:18000") == "CONNECTED"
    engine.send_notify("127.0.0.1:18000", "127.0.0.1:-1", "lwd-hixl-a", 5.0)
    assert engine._engine.sent_notify[1].notify_msg == "lwd-hixl-a"
    assert engine.get_notifies() == [("127.0.0.1:-1", "lwd-hixl-a")]
    engine.disconnect("127.0.0.1:18000", 5.0)
    assert engine._engine.disconnected == "127.0.0.1:18000"
    request = engine.submit("127.0.0.1:18000", "WRITE", 4096, 8192, 32)
    assert request == 4
    assert engine.status(request) == "COMPLETED"
    assert engine.arena_md() == json.dumps(
        {
            "version": "1.0",
            "engine_name": "127.0.0.1",
            "listen_info": "127.0.0.1:18000",
            "mem": [{"addr": 4096, "size": 1024}],
        },
        separators=(",", ":"),
    )
    client = engines.LwdHixlEngine(engines.LwdHixlEngineConfig(role="edge", addr="127.0.0.1", port=-1))
    client.initialize()
    assert client._engine.initialized[0] == "127.0.0.1:-1"


def test_runtime_allocates_selected_cloud_lease_and_waits_for_edge_async_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Buffer:
        def __init__(self, size: int) -> None:
            self.size = size

        def data_ptr(self) -> int:
            return 4096

    class _RuntimeEngine:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.closed = False
            self.status = "CONNECTING"
            self.notifications: list[tuple[str, str]] = []
            self.sent_notifications: list[tuple[str, str, str]] = []
            self.status_queries = 0
            self.notify_started = threading.Event()
            self.notify_release: threading.Event | None = None

        def initialize(self) -> None:
            pass

        def register_arena(self, addr: int, size: int) -> None:
            self.registered = (addr, size)

        def arena_md(self) -> str:
            return json.dumps(
                {
                    "version": "1.0",
                    "engine_name": self.config.listen_info,
                    "listen_info": self.config.listen_info,
                    "mem": [{"addr": 4096, "size": self.registered[1]}],
                }
            )

        def connect_async(self, remote: str, timeout_s: float) -> None:
            self.remote = remote

        def connect_status(self, remote: str) -> str:
            self.status_queries += 1
            return self.status

        def send_notify(self, remote: str, name: str, message: str, timeout_s: float) -> None:
            self.notify_started.set()
            if self.notify_release is not None:
                assert self.notify_release.wait(1.0)
            self.sent_notifications.append((remote, name, message))

        def get_notifies(self) -> list[tuple[str, str]]:
            notifications, self.notifications = self.notifications, []
            return notifications

        def disconnect(self, remote: str, timeout_s: float) -> None:
            self.disconnected = remote

        def close(self) -> None:
            self.closed = True

    runtime_module = _load_module("lwd_hixl_runtime", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_runtime.py")
    plane = protocol.LwdHixlPlane("hixl", 64, 64)
    cloud = runtime_module.LwdHixlRuntime(
        role="cloud",
        dp_idx=0,
        tp_rank=1,
        addr="127.0.0.1",
        port=18001,
        plane=plane,
        max_peers=2,
        buffer_factory=_Buffer,
        engine_factory=_RuntimeEngine,
        traffic_class=140,
        service_level=5,
    )
    assert cloud._engine.config.traffic_class == 140
    assert cloud._engine.config.service_level == 5
    cloud._register_notice = lambda *args: None
    allocation = types.SimpleNamespace(
        up=protocol.LwdHixlWindow(128, 2, 64),
        down=protocol.LwdHixlWindow(256, 4, 64),
    )

    @dataclass(frozen=True)
    class _ConnectionId:
        edge_id: str
        cloud_id: str
        dp_idx: int

    connection = types.SimpleNamespace(
        connection_id=_ConnectionId("edge", "cloud", 0),
        cloud=types.SimpleNamespace(addr="127.0.0.1", data_port=18001),
    )
    transport = cloud.build(connection, "session-a", allocation)
    peer = cloud.peer(connection.connection_id)
    assert transport.tp_rank == 1
    assert peer.channel("UP", "recv").spec.local.up.offset == 128
    assert peer.channel("DOWN", "send").spec.local.down.offset == 256
    assert cloud.build(connection, "session-a", allocation) == transport
    runtime_module._LWD_HIXL_NOTICE_CAPACITY = 1
    notice = protocol.LwdHixlTransferNotice(2, "session-a", "UP", "UP_READY", 99, 1, 32)
    peer.receive(notice)
    with pytest.raises(RuntimeError, match="queue is full"):
        peer.receive(notice)
    runtime_module._LWD_HIXL_NOTICE_CAPACITY = 4096
    cloud._engine.notifications.append(("127.0.0.1:-1", "lwd-hixl-session-a"))
    cloud.poll()
    replacement = cloud.build(connection, "session-b", allocation)
    new_peer = cloud.peer(connection.connection_id)
    assert cloud._engine.disconnected == "127.0.0.1:-1"
    assert replacement.tp_rank == transport.tp_rank
    assert replacement.up_offset_bytes == transport.up_offset_bytes
    assert new_peer is not peer
    assert new_peer.channel("UP", "recv").spec.session == "session-b"
    with pytest.raises(RuntimeError, match="aborted"):
        peer.channel("UP", "recv").submit(0, 32)
    cloud._engine.notifications.append(("127.0.0.1:-2", "lwd-hixl-session-b"))
    cloud.poll()
    cloud._engine.notifications.append(("127.0.0.1:-3", "lwd-hixl-session-b"))
    with pytest.raises(RuntimeError, match="conflicting HIXL Client"):
        cloud.poll()
    other_connection = types.SimpleNamespace(
        connection_id=_RuntimeConnectionId(edge_id="other"),
        cloud=connection.cloud,
    )
    cloud.build(other_connection, "session-c", allocation)
    cloud.remove(connection.connection_id)
    assert other_connection.connection_id in cloud._peers
    assert cloud._engine.disconnected == "127.0.0.1:-2"
    assert not cloud._engine.closed

    edge = runtime_module.LwdHixlRuntime(
        role="edge",
        dp_idx=0,
        tp_rank=0,
        addr="127.0.0.1",
        port=0,
        plane=plane,
        max_peers=1,
        buffer_factory=_Buffer,
        engine_factory=_RuntimeEngine,
    )
    edge._register_notice = lambda *args: None
    edge.build(connection, "session-a", replace(_arena(8192), remote_engine="127.0.0.1:18001"))
    edge_engine = edge.peer(connection.connection_id).engine
    monkeypatch.setattr(
        runtime_module.time,
        "sleep",
        lambda seconds: pytest.fail(f"zero-timeout wait slept for {seconds} seconds"),
    )
    assert not edge.wait(connection.connection_id, 0.0)
    assert edge_engine.status_queries == 1
    assert edge_engine.sent_notifications == []
    edge_engine.status = "CONNECTED"
    edge_engine.notify_release = threading.Event()
    assert not edge.wait(connection.connection_id, 0.0)
    assert edge_engine.notify_started.wait(1.0)
    assert not edge.wait(connection.connection_id, 0.0)
    assert edge_engine.status_queries == 3
    edge_engine.notify_release.set()
    assert edge.wait(connection.connection_id, 1.0)
    assert edge_engine.status_queries == 4
    assert edge._owned_engines[0].sent_notifications == [("127.0.0.1:18001", "127.0.0.1:-1", "lwd-hixl-session-a")]
    edge.remove(connection.connection_id)
    assert edge_engine.closed
    assert edge._owned_engines == []

    failed_connection = types.SimpleNamespace(
        connection_id=_RuntimeConnectionId(edge_id="failed"),
        cloud=connection.cloud,
    )
    edge.build(
        failed_connection,
        "session-b",
        replace(_arena(8192), remote_engine="127.0.0.1:18001"),
    )
    failed_engine = edge.peer(failed_connection.connection_id).engine
    failed_engine.status = "CONNECT_FAILED"
    with pytest.raises(RuntimeError, match="CONNECT_FAILED"):
        edge.wait(failed_connection.connection_id, 0.0)
    assert failed_engine.closed
    assert failed_connection.connection_id not in edge._peers


def test_runtime_releases_client_when_async_connect_submission_fails() -> None:
    class _Buffer:
        def __init__(self, size: int) -> None:
            self.size = size

        def data_ptr(self) -> int:
            return 4096

    class _ConnectFailureEngine:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.closed = False

        def initialize(self) -> None:
            pass

        def register_arena(self, addr: int, size: int) -> None:
            pass

        def connect_async(self, remote: str, timeout_s: float) -> None:
            raise RuntimeError("connect submission failed")

        def close(self) -> None:
            self.closed = True

    runtime_module = _load_module("lwd_hixl_runtime", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_runtime.py")
    edge = runtime_module.LwdHixlRuntime(
        role="edge",
        dp_idx=0,
        tp_rank=0,
        addr="127.0.0.1",
        port=0,
        plane=protocol.LwdHixlPlane("hixl", 64, 64),
        max_peers=1,
        buffer_factory=_Buffer,
        engine_factory=_ConnectFailureEngine,
    )
    connection = types.SimpleNamespace(
        connection_id=_RuntimeConnectionId(),
        cloud=types.SimpleNamespace(addr="127.0.0.1", data_port=18001),
    )

    with pytest.raises(RuntimeError, match="connect submission failed"):
        edge.build(
            connection,
            "session-a",
            replace(_arena(8192), remote_engine="127.0.0.1:18001"),
        )

    assert edge._owned_engines == []
    assert edge._peers == {}


def test_runtime_rejects_unfenced_cloud_removal() -> None:
    class _Buffer:
        def __init__(self, size: int) -> None:
            self.size = size

        def data_ptr(self) -> int:
            return 4096

    class _CloudEngine:
        def __init__(self, config: Any) -> None:
            self.config = config

        def initialize(self) -> None:
            pass

        def register_arena(self, addr: int, size: int) -> None:
            pass

        def arena_md(self) -> str:
            return "arena-md"

        def get_notifies(self) -> list[tuple[str, str]]:
            return []

        def disconnect(self, remote: str, timeout_s: float) -> None:
            pytest.fail("an unidentified client must not be disconnected")

    runtime_module = _load_module("lwd_hixl_runtime", "vllm_ascend/distributed/lwd_data_plane/hixl/lwd_hixl_runtime.py")
    cloud = runtime_module.LwdHixlRuntime(
        role="cloud",
        dp_idx=0,
        tp_rank=0,
        addr="127.0.0.1",
        port=18001,
        plane=protocol.LwdHixlPlane("hixl", 64, 64),
        max_peers=1,
        buffer_factory=_Buffer,
        engine_factory=_CloudEngine,
    )
    cloud._register_notice = lambda *args: None
    connection = types.SimpleNamespace(
        connection_id=_RuntimeConnectionId(),
        cloud=types.SimpleNamespace(data_port=18001),
    )
    allocation = types.SimpleNamespace(
        up=protocol.LwdHixlWindow(0, 2, 64),
        down=protocol.LwdHixlWindow(128, 4, 64),
    )
    cloud.build(connection, "session-a", allocation)

    with pytest.raises(RuntimeError, match="fenc"):
        cloud.remove(connection.connection_id)

    assert cloud.peer(connection.connection_id).session == "session-a"


def test_hixl_reset_discards_cached_queues_before_accepting_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _BaseDataPlane:
        def reset_connection(self, connection: Any) -> None:
            events.append("base-reset")

    base = types.ModuleType("vllm.distributed.lwd.lwd_data_plane")
    base.LwdDataPlane = _BaseDataPlane
    queue = types.ModuleType("vllm.distributed.lwd.lwd_transfer_queue")
    queue.LwdBaseTransferQueue = object
    request = types.ModuleType("vllm.distributed.lwd.lwd_types")
    request.LwdTransferRequest = object
    request.ConnectionId = object
    hccl_queue = types.ModuleType("vllm_ascend.distributed.lwd_data_plane.lwd_transfer_queue")
    hccl_queue.LwdTransferQueue = type("LwdTransferQueue", (), {})
    hixl_queue = types.ModuleType(f"{HIXL_PACKAGE}.lwd_hixl_transfer_queue")
    hixl_queue.LwdHixlTransferQueue = type("LwdHixlTransferQueue", (), {})
    host = types.ModuleType("vllm.distributed.lwd.host.lwd_host_channels")
    host.lwd_data_plane_comm = lambda: "hixl"
    modules = {module.__name__: module for module in (base, queue, request, hccl_queue, hixl_queue, host)}
    monkeypatch.setitem(sys.modules, "vllm.distributed.lwd.host", types.ModuleType("vllm.distributed.lwd.host"))
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    fullname = "vllm_ascend.distributed.lwd_data_plane.lwd_data_plane"
    spec = importlib.util.spec_from_file_location(
        fullname, ROOT / "vllm_ascend/distributed/lwd_data_plane/lwd_data_plane.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fullname, module)
    spec.loader.exec_module(module)
    data_plane = module.LwdDataPlane()
    monkeypatch.setattr(
        data_plane,
        "abort_connection",
        lambda connection, error: events.append("abort"),
        raising=False,
    )

    data_plane.reset_connection("connection")

    assert events == ["abort", "base-reset"]
