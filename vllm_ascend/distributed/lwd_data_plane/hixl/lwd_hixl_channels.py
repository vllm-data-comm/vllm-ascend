# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordered one-sided HIXL transfers with explicit peer authorization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Literal

from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_hixl_protocol import (
    LwdHixlRemoteArena,
    LwdHixlTransferNotice,
)

from .lwd_hixl_engine import LwdHixlEngine

LwdHixlPayloadCallback = Callable[["LwdHixlTransfer"], Any]
LwdHixlNoticeSink = Callable[[LwdHixlTransferNotice], None]


@dataclass(frozen=True)
class LwdHixlChannelSpec:
    session: str
    role: Literal["edge", "cloud"]
    channel: Literal["UP", "DOWN"]
    op: Literal["send", "recv"]
    local: LwdHixlRemoteArena
    remote: LwdHixlRemoteArena | None

    def __post_init__(self) -> None:
        expected = {
            ("edge", "UP"): "send",
            ("cloud", "UP"): "recv",
            ("cloud", "DOWN"): "send",
            ("edge", "DOWN"): "recv",
        }
        if expected.get((self.role, self.channel)) != self.op:
            raise ValueError("[LWD] invalid HIXL role/channel/op combination")


@dataclass
class LwdHixlTransfer:
    channel: LwdHixlChannel
    seqno: int
    byte_length: int
    window_id: int
    event: LwdHixlTransferEvent = field(init=False)
    request: int | None = None
    notices: dict[str, LwdHixlTransferNotice] = field(default_factory=dict)
    receive_ready: Any = None
    on_payload: LwdHixlPayloadCallback | None = None
    source_ready: Any = None
    visible: Any = None
    staged: Any = None
    ready_sent: bool = False
    ack_sent: bool = False
    payload_bound: bool = False
    done: bool = False
    error: BaseException | None = None

    def __post_init__(self) -> None:
        self.event = LwdHixlTransferEvent(self)


@dataclass
class LwdHixlTransferEvent:
    transfer: LwdHixlTransfer
    is_host_event: bool = field(default=True, init=False)

    def query(self) -> bool:
        self.transfer.channel.poll()
        if self.transfer.error is not None:
            raise RuntimeError(
                f"[LWD] HIXL {self.transfer.channel.spec.channel} seqno="
                f"{self.transfer.seqno} failed: {self.transfer.error}"
            ) from self.transfer.error
        return self.transfer.done


class LwdHixlChannel:
    def __init__(
        self,
        spec: LwdHixlChannelSpec,
        engine: LwdHixlEngine,
        notice_sink: LwdHixlNoticeSink,
        on_payload: LwdHixlPayloadCallback | None = None,
    ) -> None:
        self.spec = spec
        self._engine = engine
        self._notice_sink = notice_sink
        self._on_payload = on_payload
        self._transfers: dict[int, LwdHixlTransfer] = {}
        self._pending: dict[tuple[int, str], LwdHixlTransferNotice] = {}
        self._seen: dict[tuple[int, str], LwdHixlTransferNotice] = {}
        self._last_submitted: int | None = None
        self._abort_error: BaseException | None = None
        self.link_fenced = False
        self._lock = RLock()

    def submit(
        self,
        seqno: int,
        byte_length: int,
        receive_ready: Any = None,
        on_payload: LwdHixlPayloadCallback | None = None,
    ) -> LwdHixlTransfer:
        with self._lock:
            if self._abort_error is not None:
                raise RuntimeError("[LWD] HIXL channel is aborted") from self._abort_error
            if seqno in self._transfers or (self._last_submitted is not None and seqno <= self._last_submitted):
                raise RuntimeError(f"[LWD] duplicate HIXL seqno {seqno}")
            window_id = seqno % self._window_count()
            if not self.window_available(self.spec.channel, window_id):
                raise RuntimeError(f"[LWD] HIXL window {window_id} is still in use")
            self.spec.local.address(self.spec.channel, window_id, byte_length)
            transfer = LwdHixlTransfer(self, seqno, byte_length, window_id)
            transfer.receive_ready = receive_ready
            transfer.on_payload = on_payload
            self._transfers[seqno] = transfer
            self._last_submitted = seqno
            self._attach_notices(transfer)
            if self.spec.op == "send":
                transfer.source_ready = self._payload(transfer)
            if (self.spec.role, self.spec.channel) == ("cloud", "UP"):
                self._notify(transfer, "UP_GRANT", transfer.window_id)
            elif (self.spec.role, self.spec.channel) == ("edge", "DOWN"):
                if receive_ready is None:
                    raise ValueError("[LWD] DOWN READ requires a receive-ready event")
                self._notify(transfer, "DOWN_REQUEST", transfer.window_id)
            self.poll()
            return transfer

    def handle(self, notice: LwdHixlTransferNotice) -> None:
        with self._lock:
            try:
                self._handle(notice)
            except ValueError as exc:
                self._fail(exc)
                raise

    def _handle(self, notice: LwdHixlTransferNotice) -> None:
        self._validate_notice(notice)
        key = (notice.seqno, notice.kind)
        previous = self._seen.get(key)
        if previous is not None:
            if previous != notice:
                raise ValueError("[LWD] conflicting duplicate HIXL notice")
            return
        if notice.kind == "TRANSFER_CANCEL":
            self._seen[key] = notice
            self._fail(RuntimeError("[LWD] peer cancelled the HIXL transfer"))
            return
        transfer = self._transfers.get(notice.seqno)
        if transfer is None:
            if self._last_submitted is not None and notice.seqno <= self._last_submitted:
                return
            if len(self._pending) >= 2 * self._window_count():
                raise ValueError("[LWD] too many unanswered HIXL notices")
            self._seen[key] = notice
            self._pending[key] = notice
        else:
            self._seen[key] = notice
            self._attach_notice(transfer, notice)
        self.poll()

    def poll(self) -> int:
        with self._lock:
            if self._abort_error is not None:
                return 0
            progress = 0
            for transfer in list(self._transfers.values()):
                if not transfer.done:
                    try:
                        progress += self._advance(transfer)
                    except BaseException as exc:
                        self._fail(exc)
            return progress

    def cancel(self, seqno: int) -> None:
        with self._lock:
            self._notice_sink(LwdHixlTransferNotice(2, self.spec.session, self.spec.channel, "TRANSFER_CANCEL", seqno))
            self._fail(RuntimeError("[LWD] HIXL transfer aborted"))

    def window_available(self, channel_name: str, window_id: int) -> bool:
        with self._lock:
            if channel_name != self.spec.channel:
                raise ValueError("[LWD] queried the wrong HIXL channel")
            region = self.spec.local.up if channel_name == "UP" else self.spec.local.down
            if type(window_id) is not int or not 0 <= window_id < region.count:
                return False
            return not any(
                transfer.window_id == window_id and not transfer.done for transfer in self._transfers.values()
            )

    def _advance(self, transfer: LwdHixlTransfer) -> int:
        if transfer.request is not None:
            status = self._engine.status(transfer.request)
            if status != "COMPLETED":
                if status != "WAITING":
                    raise RuntimeError(f"[LWD] HIXL transfer status is {status}")
                return 0
            transfer.request = None
            if self.spec.op == "send":
                if (self.spec.role, self.spec.channel) == ("edge", "UP"):
                    self._notify(transfer, "UP_READY", transfer.window_id)
                    transfer.ready_sent = True
                return self._finish(transfer)
            transfer.visible = self._payload(transfer)
            transfer.payload_bound = True
        if (self.spec.role, self.spec.channel) == ("edge", "UP"):
            return self._advance_up_send(transfer)
        if (self.spec.role, self.spec.channel) == ("cloud", "UP"):
            return self._advance_up_recv(transfer)
        if (self.spec.role, self.spec.channel) == ("cloud", "DOWN"):
            return self._advance_down_send(transfer)
        return self._advance_down_recv(transfer)

    def _advance_up_send(self, transfer: LwdHixlTransfer) -> int:
        grant = transfer.notices.get("UP_GRANT")
        if grant is None or not self._query(transfer.source_ready):
            return 0
        self._submit_transfer(transfer, "WRITE", grant)
        return 1

    def _advance_up_recv(self, transfer: LwdHixlTransfer) -> int:
        if transfer.notices.get("UP_READY") is None:
            return 0
        if not transfer.payload_bound:
            events = self._payload(transfer)
            if not isinstance(events, tuple) or len(events) != 2:
                raise RuntimeError("[LWD] cloud UP payload must return visibility and staged events")
            transfer.visible, transfer.staged = events
            transfer.payload_bound = True
        if self._query(transfer.visible) and self._query(transfer.staged):
            return self._finish(transfer)
        return 0

    def _advance_down_send(self, transfer: LwdHixlTransfer) -> int:
        request = transfer.notices.get("DOWN_REQUEST")
        if request is None or not self._query(transfer.source_ready):
            return 0
        if not transfer.ready_sent:
            region = self.spec.local.down
            region.validate_address(request.window_id, transfer.byte_length)
            self._notify(transfer, "DOWN_READY", transfer.window_id)
            transfer.ready_sent = True
            return 1
        if transfer.notices.get("DOWN_ACK") is not None:
            return self._finish(transfer)
        return 0

    def _advance_down_recv(self, transfer: LwdHixlTransfer) -> int:
        if transfer.payload_bound:
            if not self._query(transfer.visible):
                return 0
            if not transfer.ack_sent:
                ready = transfer.notices["DOWN_READY"]
                self._notify(transfer, "DOWN_ACK", ready.window_id)
                transfer.ack_sent = True
            return self._finish(transfer)
        ready = transfer.notices.get("DOWN_READY")
        if ready is None or not self._query(transfer.receive_ready):
            return 0
        self._submit_transfer(transfer, "READ", ready)
        return 1

    def _submit_transfer(self, transfer: LwdHixlTransfer, operation: str, notice: LwdHixlTransferNotice) -> None:
        local_addr = self.spec.local.address(self.spec.channel, transfer.window_id, transfer.byte_length)
        if self.spec.remote is None:
            raise RuntimeError("[LWD] an active HIXL transfer requires a remote arena")
        remote_addr = self.spec.remote.address(self.spec.channel, notice.window_id, transfer.byte_length)
        transfer.request = self._engine.submit(
            self.spec.remote.remote_engine,
            operation,
            local_addr,
            remote_addr,
            transfer.byte_length,
        )

    def _attach_notices(self, transfer: LwdHixlTransfer) -> None:
        for (seqno, kind), notice in list(self._pending.items()):
            if seqno == transfer.seqno:
                self._attach_notice(transfer, notice)
                del self._pending[(seqno, kind)]

    def _attach_notice(self, transfer: LwdHixlTransfer, notice: LwdHixlTransferNotice) -> None:
        if notice.byte_length != transfer.byte_length:
            raise ValueError("[LWD] HIXL notice byte length does not match the transfer")
        region = self.spec.local.up if self.spec.channel == "UP" else self.spec.local.down
        region.validate_address(notice.window_id, transfer.byte_length)
        previous = transfer.notices.get(notice.kind)
        if previous is not None and previous != notice:
            raise ValueError("[LWD] conflicting HIXL transfer notice")
        transfer.notices[notice.kind] = notice

    def _validate_notice(self, notice: LwdHixlTransferNotice) -> None:
        if notice.protocol_version != 2 or notice.session != self.spec.session:
            raise ValueError("[LWD] HIXL notice belongs to another protocol or session")
        if notice.channel != self.spec.channel:
            raise ValueError("[LWD] HIXL notice belongs to another channel")
        accepted = {
            ("edge", "UP"): {"UP_GRANT"},
            ("cloud", "UP"): {"UP_READY"},
            ("cloud", "DOWN"): {"DOWN_REQUEST", "DOWN_ACK"},
            ("edge", "DOWN"): {"DOWN_READY"},
        }[(self.spec.role, self.spec.channel)]
        if notice.kind != "TRANSFER_CANCEL" and notice.kind not in accepted:
            raise ValueError("[LWD] unexpected HIXL notice kind")

    def _notify(self, transfer: LwdHixlTransfer, kind: str, window_id: int) -> None:
        self._notice_sink(
            LwdHixlTransferNotice(
                2,
                self.spec.session,
                self.spec.channel,
                kind,
                transfer.seqno,
                window_id,
                transfer.byte_length,
            )
        )

    def _payload(self, transfer: LwdHixlTransfer) -> Any:
        callback = transfer.on_payload or self._on_payload
        return callback(transfer) if callback is not None else None

    def _query(self, event: Any) -> bool:
        return event is None or bool(event.query())

    def _finish(self, transfer: LwdHixlTransfer) -> int:
        transfer.done = True
        self._transfers.pop(transfer.seqno, None)
        for key in list(self._seen):
            if key[0] == transfer.seqno:
                self._seen.pop(key, None)
        return 1

    def _fail(self, error: BaseException, *, link_fenced: bool = False) -> None:
        with self._lock:
            if self._abort_error is None:
                self._abort_error = error
            self.link_fenced = self.link_fenced or link_fenced
            for transfer in self._transfers.values():
                if not transfer.done:
                    transfer.error = error

    def _window_count(self) -> int:
        region = self.spec.local.up if self.spec.channel == "UP" else self.spec.local.down
        return region.count
