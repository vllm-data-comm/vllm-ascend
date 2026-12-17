# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""LWD arena geometry derived from negotiated HIXL transport metadata."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any

from vllm.v1.lwd_control.lwd_dynamic_membership.lwd_hixl_protocol import (
    LwdHixlDescriptor,
    LwdHixlDPTransport,
    LwdHixlRemoteArena,
    LwdHixlWindow,
)


class LwdHixlArenaLedger:
    def __init__(self, arena: LwdHixlRemoteArena) -> None:
        self._arena = arena

    def contains(self, channel: str, window_id: int, byte_length: int) -> bool:
        try:
            self._arena.address(channel, window_id, byte_length)
        except ValueError:
            return False
        return True

    def address(self, channel: str, window_id: int, byte_length: int) -> int:
        return self._arena.address(channel, window_id, byte_length)


def lwd_hixl_local_arena(
    engine_name: str,
    arena_addr: int,
    arena_size: int,
    up: LwdHixlWindow,
    down: LwdHixlWindow,
) -> LwdHixlRemoteArena:
    arena = LwdHixlRemoteArena(engine_name, arena_addr, arena_size, up, down)
    if up.end > arena_size or down.end > arena_size:
        raise ValueError("[LWD] window region exceeds the arena")
    if max(up.offset, down.offset) < min(up.end, down.end):
        raise ValueError("[LWD] UP and DOWN window regions overlap")
    return arena


def lwd_hixl_remote_arena(descriptor: LwdHixlDescriptor, transport: LwdHixlDPTransport) -> LwdHixlRemoteArena:
    return transport.arena(descriptor)


@cache
def _lwd_hixl_dtype_size(dtype: Any) -> int:
    named_sizes = {"bf16": 2, "bfloat16": 2, "int64": 8}
    if isinstance(dtype, str) and dtype in named_sizes:
        return named_sizes[dtype]
    import torch

    try:
        return torch.finfo(dtype).bits // 8
    except TypeError:
        return torch.iinfo(dtype).bits // 8


@dataclass(frozen=True)
class LwdHixlPayload:
    tensor: Any
    aux_tensor: Any | None
    byte_length: int


@dataclass(frozen=True)
class LwdHixlDeviceArena:
    buffer: Any
    geometry: LwdHixlRemoteArena

    def __post_init__(self) -> None:
        if self.buffer.data_ptr() != self.geometry.arena_addr:
            raise ValueError("[LWD] HIXL arena buffer and geometry addresses differ")

    def payload(
        self,
        channel: str,
        window_id: int,
        *,
        num_elements: int,
        dtype: Any = None,
        aux_num_elements: int = 0,
        aux_dtype: Any = None,
    ) -> LwdHixlPayload:
        if dtype is None or (aux_num_elements and aux_dtype is None):
            import torch

            dtype = torch.bfloat16 if dtype is None else dtype
            aux_dtype = torch.int64 if aux_dtype is None else aux_dtype
        if num_elements < 0 or aux_num_elements < 0:
            raise ValueError("[LWD] HIXL payload elements must be non-negative")
        main_bytes = num_elements * _lwd_hixl_dtype_size(dtype)
        aux_bytes = aux_num_elements * _lwd_hixl_dtype_size(aux_dtype or dtype)
        byte_length = main_bytes + aux_bytes
        absolute = self.geometry.address(channel, window_id, byte_length)
        window = self.buffer.narrow(0, absolute - self.geometry.arena_addr, byte_length)
        tensor = window.narrow(0, 0, main_bytes).view(dtype)
        aux_tensor = window.narrow(0, main_bytes, aux_bytes).view(aux_dtype) if aux_num_elements else None
        return LwdHixlPayload(tensor, aux_tensor, byte_length)
