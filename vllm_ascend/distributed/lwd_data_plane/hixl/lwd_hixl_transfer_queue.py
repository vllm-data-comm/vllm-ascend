# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""NPU payload staging for the ordered one-sided HIXL channels."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from vllm.distributed.lwd.lwd_transfer_future import LwdTransferFuture
from vllm.distributed.lwd.lwd_transfer_queue import (
    LwdBaseTransferQueue,
    lwd_scramble_seed_for,
)
from vllm.distributed.lwd.lwd_types import LwdChannelType

from .lwd_hixl_channels import LwdHixlTransfer


class _LwdLazyTorch:
    def __getattr__(self, name: str) -> Any:
        return getattr(import_module("torch"), name)


torch = _LwdLazyTorch()


class LwdHixlStagedEvent:
    def __init__(self) -> None:
        self._event: Any = None
        self._transfer: LwdHixlTransfer | None = None

    def attach(self, transfer: LwdHixlTransfer) -> None:
        self._transfer = transfer

    def bind(self, event: Any) -> None:
        self._event = event

    def query(self) -> bool:
        if self._event is not None:
            return bool(self._event.query())
        if self._transfer is not None and self._transfer.error is not None:
            if not self._transfer.payload_bound and self._transfer.channel.link_fenced:
                return True
            raise RuntimeError(
                f"[LWD] HIXL receive aborted before D2H was bound: {self._transfer.error}"
            ) from self._transfer.error
        return False


class LwdHixlTransferQueue(LwdBaseTransferQueue):
    def __init__(self, connection: Any, channel_type: Any, op: str, peer: Any) -> None:
        super().__init__(connection, channel_type, op)
        self._peer = peer
        self._channel = peer.channel(channel_type, op)
        self._transfer_stream: Any = None
        self._copy_stream: Any = None

    def abort(self, error: BaseException) -> None:
        self._channel._fail(error)
        super().abort(error)

    def _stream(self) -> Any:
        if self._transfer_stream is None:
            self._transfer_stream = torch.npu.Stream()
        return self._transfer_stream

    def _d2h_stream(self) -> Any:
        if self._copy_stream is None:
            self._copy_stream = torch.npu.Stream()
        return self._copy_stream

    def _execute(
        self,
        req: Any,
        predecessor: LwdTransferFuture | None,
        into: LwdTransferFuture | None = None,
    ) -> LwdTransferFuture:
        if req.seqno is None:
            raise ValueError("[LWD] HIXL transfers require a sequence number")
        if req.aux_num_elements and self.channel_type != LwdChannelType.UP:
            raise ValueError("[LWD] auxiliary payloads are UP-only")
        staged_event = LwdHixlStagedEvent() if req.stage_segments is not None else None
        payload = self._payload(req, req.seqno % self._channel._window_count())
        tensor = None if self.op == "send" else self._receive_tensor(req, payload.tensor)
        transfer = self._channel.submit(
            req.seqno,
            payload.byte_length,
            receive_ready=req.recv_buffer_ready_event,
            on_payload=lambda current: self._on_payload(req, current, payload, staged_event),
        )
        if staged_event is not None:
            staged_event.attach(transfer)
        kwargs = {
            "tensor": tensor,
            "keepalive": (req.tensor, req.aux_tensor) if self.op == "send" else None,
            "aux_tensor": None if self.op == "send" else payload.aux_tensor,
            "staged_event": staged_event,
        }
        self._channel.poll()
        if into is None:
            return LwdTransferFuture(req, [transfer], transfer.event, **kwargs)
        into._bind(handles=[transfer], done_event=transfer.event, **kwargs)
        return into

    def _payload(self, req: Any, window_id: int) -> Any:
        return self._peer.arena.payload(
            self.channel_type.name if hasattr(self.channel_type, "name") else self.channel_type,
            window_id,
            num_elements=req.num_elements,
            dtype=torch.bfloat16,
            aux_num_elements=req.aux_num_elements,
            aux_dtype=req.aux_dtype,
        )

    def _copy_source(self, req: Any, payload: Any) -> Any:
        if self.op != "send":
            return None
        event = torch.npu.Event()
        with torch.npu.stream(torch.npu.current_stream()):
            assert req.tensor is not None
            payload.tensor.copy_(req.tensor, non_blocking=True)
            if req.aux_tensor is not None:
                payload.aux_tensor.copy_(req.aux_tensor, non_blocking=True)
            event.record()
        return event

    def _on_payload(
        self,
        req: Any,
        transfer: LwdHixlTransfer,
        payload: Any,
        staged_event: LwdHixlStagedEvent | None,
    ) -> Any:
        if self.op == "send":
            return self._copy_source(req, payload)
        stream = self._stream()
        with torch.npu.stream(stream):
            if req.recv_buffer_ready_event is not None:
                stream.wait_event(req.recv_buffer_ready_event)
            destination = self._receive_tensor(req, payload.tensor)
            seed = lwd_scramble_seed_for(req)
            if seed is not None:
                from vllm.distributed.lwd.lwd_payload_scrambler import (
                    lwd_get_payload_scrambler,
                )

                lwd_get_payload_scrambler().descramble(payload.tensor, seed=seed)
            if destination.data_ptr() != payload.tensor.data_ptr():
                if req.stage_segments is not None:
                    raise ValueError("[LWD] cloud UP staging requires its registered arena view")
                destination.copy_(payload.tensor, non_blocking=True)
            visible = torch.npu.Event()
            visible.record()
        if staged_event is None:
            return visible
        self._validate_stage_segments(req)
        copy_stream = self._d2h_stream()
        copy_stream.wait_event(visible)
        with torch.npu.stream(copy_stream):
            for dst, src_offset, numel in req.stage_segments or ():
                dst.copy_(payload.tensor[src_offset : src_offset + numel], non_blocking=True)
            staged = torch.npu.Event()
            staged.record()
        staged_event.bind(staged)
        return visible, staged

    @staticmethod
    def _receive_tensor(req: Any, tensor: Any) -> Any:
        destination = req.recv_buffer if req.recv_buffer is not None else tensor
        if destination.numel() != req.num_elements:
            raise ValueError(
                f"[LWD] recv_buffer numel {destination.numel()} != requested num_elements {req.num_elements}"
            )
        return destination
