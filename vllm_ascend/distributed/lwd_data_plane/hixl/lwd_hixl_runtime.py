# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-Worker HIXL engines, leased arenas and bounded notice routing."""

from __future__ import annotations

import contextlib
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any

from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_hixl_protocol import (
    LwdHixlDPTransport,
    LwdHixlPlane,
    LwdHixlRemoteArena,
    LwdHixlTransferNotice,
    LwdHixlWindow,
)

from .lwd_hixl_arena import LwdHixlDeviceArena
from .lwd_hixl_channels import LwdHixlChannel, LwdHixlChannelSpec
from .lwd_hixl_engine import LwdHixlEngine, LwdHixlEngineConfig

_LWD_HIXL_CONNECT_TIMEOUT_S = 30.0
_LWD_HIXL_DISCONNECT_TIMEOUT_S = 5.0
_LWD_HIXL_NOTICE_CAPACITY = 4096
_LWD_HIXL_BIND_PREFIX = "lwd-hixl-"


class LwdHixlPeerError(RuntimeError):
    def __init__(self, connection: Any, cause: Exception) -> None:
        self.connection = connection
        super().__init__(f"[LWD] HIXL poll failed for {connection}: {cause}")


class LwdHixlPeer:
    def __init__(
        self,
        connection: Any,
        session: str,
        role: str,
        engine: Any,
        arena: LwdHixlDeviceArena,
        remote: LwdHixlRemoteArena | None,
        notice_sink: Callable[[Any, LwdHixlTransferNotice], None],
    ) -> None:
        self.connection = connection
        self.session = session
        self.role = role
        self.engine = engine
        self.arena = arena
        self._notices: deque[LwdHixlTransferNotice] = deque()
        self._channels: dict[tuple[str, str], LwdHixlChannel] = {}
        self.client_engine: str | None = None
        self.bind_future: Future[None] | None = None
        self.fenced = False
        self.closed = False
        for channel, op in (("UP", "send"), ("DOWN", "recv")):
            if role == "cloud":
                op = "recv" if channel == "UP" else "send"
            spec = LwdHixlChannelSpec(session, role, channel, op, arena.geometry, remote)
            self._channels[(channel, op)] = LwdHixlChannel(
                spec,
                engine,
                lambda notice: notice_sink(connection, notice),
            )

    def channel(self, channel_type: Any, op: str) -> LwdHixlChannel:
        name = channel_type if isinstance(channel_type, str) else channel_type.name
        return self._channels[(name, op)]

    def receive(self, notice: LwdHixlTransferNotice) -> None:
        if len(self._notices) >= _LWD_HIXL_NOTICE_CAPACITY:
            raise RuntimeError(f"[LWD] HIXL notice queue is full for {self.connection}")
        self._notices.append(notice)

    def poll(self) -> None:
        while self._notices:
            notice = self._notices.popleft()
            if notice.channel == "UP":
                op = "send" if self.role == "edge" else "recv"
            else:
                op = "recv" if self.role == "edge" else "send"
            self.channel(notice.channel, op).handle(notice)
        for channel in self._channels.values():
            channel.poll()

    def abort(self, error: BaseException, *, link_fenced: bool = False) -> None:
        self.fenced = self.fenced or link_fenced
        for channel in self._channels.values():
            channel._fail(error, link_fenced=self.fenced)


class LwdHixlRuntime:
    def __init__(
        self,
        *,
        role: str,
        dp_idx: int,
        tp_rank: int,
        addr: str,
        port: int,
        plane: LwdHixlPlane,
        max_peers: int,
        buffer_factory: Callable[[int], Any] | None = None,
        engine_factory: Callable[[LwdHixlEngineConfig], Any] = LwdHixlEngine,
        traffic_class: int = 136,
        service_level: int = 4,
    ) -> None:
        self.role = role
        self.dp_idx = dp_idx
        self.tp_rank = tp_rank
        self.addr = addr
        self.port = port
        self.plane = plane
        self.max_peers = max_peers
        self.traffic_class = traffic_class
        self.service_level = service_level
        self._buffer_factory = buffer_factory or self._allocate_buffer
        self._engine_factory = engine_factory
        self._peers: dict[Any, LwdHixlPeer] = {}
        self._owned_engines: list[Any] = []
        self._peer_bytes = plane.up_window_size * 2 + plane.down_window_size * 4
        self._buffer: Any = None
        self._engine: Any = None
        self._arena_md = ""
        self._register_notice = self._register_notice_receiver
        self._bind_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="lwd-hixl-bind") if role == "edge" else None
        )
        if role == "cloud":
            config = LwdHixlEngineConfig(role, addr, port, self.traffic_class, self.service_level)
            self._engine = self._make_engine(config, max_peers * self._peer_bytes)
            self._buffer = self._last_buffer
            self._arena_md = self._engine.arena_md()

    @staticmethod
    def _allocate_buffer(size: int) -> Any:
        import torch

        return torch.empty(size, dtype=torch.uint8, device="npu")

    def _make_engine(self, config: LwdHixlEngineConfig, size: int) -> Any:
        engine = self._engine_factory(config)
        engine.initialize()
        self._last_buffer = self._buffer_factory(size)
        engine.register_arena(self._last_buffer.data_ptr(), size)
        return engine

    def endpoint_material(self) -> list[str]:
        return [self._arena_md] if self.role == "cloud" else []

    def build(self, connection: Any, session: str, metadata: Any) -> Any:
        connection_id = connection.connection_id
        if connection_id.dp_idx != self.dp_idx:
            return None
        if connection_id in self._peers:
            peer = self._peers[connection_id]
            if peer.session == session:
                return self._transport(connection_id) if self.role == "cloud" else True
            self.remove(connection_id)
        if self.role == "cloud":
            if connection.cloud.data_port != self.port:
                return None
            peer = self._build_cloud_peer(connection_id, session, metadata)
            result: Any = self._transport(connection_id, peer)
        else:
            expected = LwdHixlEngineConfig("cloud", connection.cloud.addr, connection.cloud.data_port).listen_info
            if metadata.remote_engine != expected:
                raise ValueError("[LWD] HIXL remote arena listener does not match its DP")
            peer = self._build_edge_peer(connection_id, session, metadata)
            result = True
        self._peers[connection_id] = peer
        self._register_notice(connection_id, peer.receive)
        return result

    def _build_cloud_peer(self, connection_id: Any, session: str, allocation: Any) -> LwdHixlPeer:
        local = LwdHixlRemoteArena(
            self._engine.config.listen_info,
            self._buffer.data_ptr(),
            self.max_peers * self._peer_bytes,
            allocation.up,
            allocation.down,
        )
        arena = LwdHixlDeviceArena(self._buffer, local)
        return LwdHixlPeer(connection_id, session, self.role, self._engine, arena, None, self._send_notice)

    def _build_edge_peer(self, connection_id: Any, session: str, remote: LwdHixlRemoteArena) -> LwdHixlPeer:
        client_port = -len(self._owned_engines) - 1
        config = LwdHixlEngineConfig(self.role, self.addr, client_port, self.traffic_class, self.service_level)
        engine = self._make_engine(config, self._peer_bytes)
        self._owned_engines.append(engine)
        local = LwdHixlRemoteArena(
            config.listen_info,
            self._last_buffer.data_ptr(),
            self._peer_bytes,
            LwdHixlWindow(0, 2, self.plane.up_window_size),
            LwdHixlWindow(2 * self.plane.up_window_size, 4, self.plane.down_window_size),
        )
        peer = LwdHixlPeer(
            connection_id,
            session,
            self.role,
            engine,
            LwdHixlDeviceArena(self._last_buffer, local),
            remote,
            self._send_notice,
        )
        try:
            engine.connect_async(remote.remote_engine, _LWD_HIXL_CONNECT_TIMEOUT_S)
        except BaseException:
            engine.close()
            self._owned_engines.remove(engine)
            raise
        return peer

    def _transport(self, connection_id: Any, peer: LwdHixlPeer | None = None) -> LwdHixlDPTransport:
        peer = peer or self.peer(connection_id)
        geometry = peer.arena.geometry
        return LwdHixlDPTransport(
            self.dp_idx,
            self.tp_rank,
            self._arena_md,
            geometry.up.count,
            geometry.down.count,
            geometry.up.offset,
            geometry.down.offset,
        )

    def wait(self, connection_id: Any, timeout_s: float) -> bool | None:
        if connection_id.dp_idx != self.dp_idx:
            return None
        if self.role == "cloud":
            return connection_id in self._peers
        peer = self.peer(connection_id)
        deadline = time.monotonic() + timeout_s
        remote = peer.channel("UP", "send").spec.remote
        assert remote is not None
        while True:
            status = peer.engine.connect_status(remote.remote_engine)
            if status == "CONNECTED":
                if peer.bind_future is None:
                    assert self._bind_executor is not None
                    peer.bind_future = self._bind_executor.submit(
                        peer.engine.send_notify,
                        remote.remote_engine,
                        peer.engine.config.listen_info,
                        f"{_LWD_HIXL_BIND_PREFIX}{peer.session}",
                        _LWD_HIXL_DISCONNECT_TIMEOUT_S,
                    )
                try:
                    peer.bind_future.result(timeout=max(0.0, deadline - time.monotonic()))
                except FutureTimeoutError:
                    return False
                return True
            if status in ("NOT_CONNECT", "CONNECT_FAILED"):
                error = RuntimeError(f"[LWD] HIXL connection failed with status {status}")
                peer.abort(error, link_fenced=True)
                self._close_edge_peer(peer)
                self._peers.pop(connection_id, None)
                raise error
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.001)

    def peer(self, connection_id: Any) -> LwdHixlPeer:
        try:
            return self._peers[connection_id]
        except KeyError:
            raise RuntimeError(f"[LWD] no HIXL peer for {connection_id}") from None

    def poll(self) -> None:
        if self.role == "cloud":
            self._bind_clients()
        for connection_id, peer in tuple(self._peers.items()):
            try:
                peer.poll()
            except Exception as exc:
                raise LwdHixlPeerError(connection_id, exc) from exc

    def _bind_clients(self) -> None:
        peers = {peer.session: peer for peer in self._peers.values()}
        for client_engine, message in self._engine.get_notifies():
            if not message.startswith(_LWD_HIXL_BIND_PREFIX):
                continue
            peer = peers.get(message.removeprefix(_LWD_HIXL_BIND_PREFIX))
            if peer is None:
                continue
            if peer.client_engine not in (None, client_engine):
                raise RuntimeError("[LWD] conflicting HIXL Client binding")
            peer.client_engine = client_engine

    def quiesce(self, connection_id: Any) -> bool | None:
        if connection_id.dp_idx != self.dp_idx:
            return None
        peer = self.peer(connection_id)
        if peer.fenced:
            return True
        if self.role == "cloud":
            self._bind_clients()
            remote_engine = peer.client_engine
            if remote_engine is None:
                raise RuntimeError(f"[LWD] cannot fence HIXL peer {connection_id} without its Client binding")
        else:
            remote = peer.channel("UP", "send").spec.remote
            assert remote is not None
            remote_engine = remote.remote_engine
            if peer.bind_future is not None:
                with contextlib.suppress(Exception):
                    peer.bind_future.result(timeout=_LWD_HIXL_DISCONNECT_TIMEOUT_S)
        peer.engine.disconnect(remote_engine, _LWD_HIXL_DISCONNECT_TIMEOUT_S)
        peer.abort(RuntimeError("[LWD] HIXL peer was removed"), link_fenced=True)
        if self.role == "edge":
            self._close_edge_peer(peer)
        return True

    def _close_edge_peer(self, peer: LwdHixlPeer) -> None:
        if peer.closed:
            return
        peer.engine.close()
        peer.closed = True
        self._owned_engines.remove(peer.engine)

    def remove(self, connection_id: Any) -> bool | None:
        if connection_id.dp_idx != self.dp_idx:
            return None
        peer = self._peers.get(connection_id)
        if peer is None:
            return None
        self.quiesce(connection_id)
        self._peers.pop(connection_id, None)
        return True

    def close(self) -> None:
        for connection_id in tuple(self._peers):
            self.remove(connection_id)
        if self._engine is not None:
            self._engine.close()
        for engine in tuple(self._owned_engines):
            engine.close()
            self._owned_engines.remove(engine)
        if self._bind_executor is not None:
            self._bind_executor.shutdown(wait=True)

    @staticmethod
    def _remote_listen_info(remote: LwdHixlRemoteArena) -> str:
        return remote.remote_engine

    @staticmethod
    def _send_notice(connection_id: Any, notice: LwdHixlTransferNotice) -> None:
        from vllm.v1.lwd_control.lwd_comm.lwd_data_plane_hooks import (
            lwd_send_hixl_notice,
        )

        lwd_send_hixl_notice(connection_id, notice)

    @staticmethod
    def _register_notice_receiver(connection_id: Any, receiver: Callable[[Any], None]) -> None:
        from vllm.v1.lwd_control.lwd_comm.lwd_data_plane_hooks import (
            register_hixl_notice_receiver,
        )

        register_hixl_notice_receiver(connection_id, receiver)


_LWD_ACTIVE_HIXL_RUNTIME: LwdHixlRuntime | None = None


def lwd_get_hixl_runtime() -> LwdHixlRuntime:
    if _LWD_ACTIVE_HIXL_RUNTIME is None:
        raise RuntimeError("[LWD] HIXL Worker runtime is not initialized")
    return _LWD_ACTIVE_HIXL_RUNTIME


def lwd_init_hixl_runtime() -> LwdHixlRuntime:
    global _LWD_ACTIVE_HIXL_RUNTIME
    from vllm.config import get_current_vllm_config
    from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
    from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_hixl_runtime import (
        lwd_hixl_plane_from_config,
    )

    config = get_current_vllm_config()
    topology = config.lwd_config.topology
    dp_idx = config.parallel_config.data_parallel_index
    dp = config.lwd_config.instance.dp[dp_idx]
    tp_rank = get_tensor_model_parallel_rank()
    port = topology.hixl_data_port(dp, tp_rank) if config.lwd_config.role == "cloud" else 0
    data_plane_qos = topology.qos.data_plane if topology.qos is not None else None
    if data_plane_qos is None or data_plane_qos.traffic_class is None or data_plane_qos.sl is None:
        raise ValueError("[LWD] HIXL requires numeric data-plane traffic_class and sl")
    _LWD_ACTIVE_HIXL_RUNTIME = LwdHixlRuntime(
        role=config.lwd_config.role,
        dp_idx=dp_idx,
        tp_rank=tp_rank,
        addr=dp.addr,
        port=port,
        plane=lwd_hixl_plane_from_config(),
        max_peers=topology.deployment.data_plane_hixl.max_peers_per_endpoint,
        traffic_class=data_plane_qos.traffic_class,
        service_level=data_plane_qos.sl,
    )
    return _LWD_ACTIVE_HIXL_RUNTIME


def lwd_hixl_endpoint_material() -> list[str]:
    return lwd_get_hixl_runtime().endpoint_material()


def lwd_close_hixl_runtime() -> None:
    global _LWD_ACTIVE_HIXL_RUNTIME
    if _LWD_ACTIVE_HIXL_RUNTIME is not None:
        _LWD_ACTIVE_HIXL_RUNTIME.close()
        _LWD_ACTIVE_HIXL_RUNTIME = None
