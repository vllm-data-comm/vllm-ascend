# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin typed wrapper around the HIXL Python binding."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any


@dataclass(frozen=True)
class LwdHixlEngineConfig:
    role: str
    addr: str
    port: int
    traffic_class: int = 136
    service_level: int = 4

    def __post_init__(self) -> None:
        if self.role not in ("edge", "cloud"):
            raise ValueError("[LWD] HIXL role must be edge or cloud")
        if not self.addr or type(self.port) is not int or self.port > 65535:
            raise ValueError("[LWD] invalid HIXL listen address")
        if self.role == "cloud" and not 1 <= self.port <= 65535:
            raise ValueError("[LWD] HIXL Server requires a valid listen port")
        if not 0 <= self.traffic_class <= 255 or self.traffic_class % 4:
            raise ValueError("[LWD] HIXL traffic class must be a multiple of four")
        if not 0 <= self.service_level <= 7:
            raise ValueError("[LWD] HIXL service level must be in [0, 7]")

    @property
    def listen_info(self) -> str:
        return f"[{self.addr}]:{self.port}" if ":" in self.addr else f"{self.addr}:{self.port}"


@dataclass
class LwdHixlEngine:
    config: LwdHixlEngineConfig
    _binding: ModuleType = field(init=False, repr=False)
    _engine: Any = field(init=False, repr=False)
    _arena_addr: int | None = field(default=None, init=False)
    _arena_size: int | None = field(default=None, init=False)
    _mem_handle: int | None = field(default=None, init=False)

    def initialize(self) -> None:
        self._binding = importlib.import_module("hixl")
        self._engine = self._binding.Hixl()
        resource_config = {
            "comm_resource_config.protocol_desc": ["roce:host" if self.config.role == "edge" else "roce:device"],
            "comm_resource_config.listen_port": self.config.port,
            "roce_config": {"enable_host_device_hybrid": True},
        }
        options = {
            self._binding.OPTION_AUTO_CONNECT: "0",
            self._binding.OPTION_BUFFER_POOL: "0:0",
            self._binding.OPTION_GLOBAL_RESOURCE_CONFIG: json.dumps(resource_config, separators=(",", ":")),
            self._binding.OPTION_RDMA_TRAFFIC_CLASS: str(self.config.traffic_class),
            self._binding.OPTION_RDMA_SERVICE_LEVEL: str(self.config.service_level),
        }
        local_engine = (
            self.config.addr if self.config.role == "edge" and self.config.port >= 0 else self.config.listen_info
        )
        self._check(self._engine.initialize(local_engine, options), "initialize")

    def register_arena(self, addr: int, size: int) -> None:
        if self._arena_addr is not None:
            raise RuntimeError("[LWD] only one business arena may be registered per endpoint")
        if type(addr) is not int or addr <= 0 or type(size) is not int or size <= 0:
            raise ValueError("[LWD] HIXL arena address and size must be positive")
        desc = self._binding.MemDesc(addr=addr, len=size)
        ret, handle = self._engine.register_mem(desc, self._binding.MemType.MEM_DEVICE)
        self._check(ret, "register_mem")
        self._arena_addr, self._arena_size, self._mem_handle = addr, size, handle

    def connect(self, remote: str, timeout_s: float) -> None:
        if not remote or timeout_s <= 0:
            raise ValueError("[LWD] HIXL connection requires a peer and positive timeout")
        ret = self._engine.connect(remote, timeout_in_millis=max(1, int(timeout_s * 1000)))
        self._check(ret, "connect")

    def connect_async(self, remote: str, timeout_s: float) -> None:
        if not remote or timeout_s <= 0:
            raise ValueError("[LWD] HIXL connection requires a peer and positive timeout")
        ret = self._engine.connect_async(remote, timeout_in_millis=max(1, int(timeout_s * 1000)))
        self._check(ret, "connect_async")

    def connect_status(self, remote: str) -> str:
        ret, status = self._engine.get_async_connect_status(remote)
        self._check(ret, "get_async_connect_status")
        for name in (
            "NOT_CONNECT",
            "CONNECT_PENDING",
            "CONNECTING",
            "CONNECTED",
            "CONNECT_FAILED",
            "DISCONNECT_PENDING",
            "DISCONNECTING",
        ):
            if status == getattr(self._binding.AsyncConnectStatus, name):
                return name
        raise RuntimeError(f"[LWD] unknown HIXL connection status: {status!r}")

    def send_notify(self, remote: str, name: str, message: str, timeout_s: float) -> None:
        notify = self._binding.NotifyDesc(name=name, notify_msg=message)
        ret = self._engine.send_notify(remote, notify, timeout_in_millis=max(1, int(timeout_s * 1000)))
        self._check(ret, "send_notify")

    def get_notifies(self) -> list[tuple[str, str]]:
        ret, notifies = self._engine.get_notifies()
        self._check(ret, "get_notifies")
        return [(notify.name, notify.notify_msg) for notify in notifies]

    def disconnect(self, remote: str, timeout_s: float) -> None:
        ret = self._engine.disconnect(remote, timeout_in_millis=max(1, int(timeout_s * 1000)))
        self._check(ret, "disconnect")

    def submit(self, remote: str, operation: str, local_addr: int, remote_addr: int, length: int) -> int:
        if operation not in ("READ", "WRITE"):
            raise ValueError("[LWD] HIXL operation must be READ or WRITE")
        desc = self._binding.TransferOpDesc(local_addr=local_addr, remote_addr=remote_addr, len=length)
        op = getattr(self._binding.TransferOp, operation)
        ret, request = self._engine.transfer_async(remote, op, [desc])
        self._check(ret, "transfer_async")
        return request

    def status(self, request: int) -> str:
        ret, status = self._engine.get_transfer_status(request)
        self._check(ret, "get_transfer_status")
        for name in ("WAITING", "COMPLETED", "TIMEOUT", "FAILED"):
            if status == getattr(self._binding.TransferStatus, name):
                return name
        raise RuntimeError(f"[LWD] unknown HIXL transfer status: {status!r}")

    def arena_md(self) -> str:
        if self._arena_addr is None or self._arena_size is None:
            raise RuntimeError("[LWD] HIXL arena has not been registered")
        return json.dumps(
            {
                "version": "1.0",
                "engine_name": self.config.addr if self.config.role == "edge" else self.config.listen_info,
                "listen_info": self.config.listen_info,
                "mem": [{"addr": self._arena_addr, "size": self._arena_size}],
            },
            separators=(",", ":"),
        )

    def close(self) -> None:
        if self._mem_handle is not None:
            ret = self._engine.deregister_mem(self._mem_handle)
            self._check(ret, "deregister_mem")
            self._mem_handle = None
        self._engine.finalize()

    def _check(self, ret: int, operation: str) -> None:
        if ret != self._binding.SUCCESS:
            raise RuntimeError(f"[LWD] HIXL {operation} failed with status {ret}")
