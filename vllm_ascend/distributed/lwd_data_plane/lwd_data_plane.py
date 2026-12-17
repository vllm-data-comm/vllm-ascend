# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""NPU backend selection for the public LWD data plane."""

from __future__ import annotations

from vllm.distributed.lwd.lwd_data_plane import LwdDataPlane as LwdBaseDataPlane
from vllm.distributed.lwd.lwd_transfer_queue import LwdBaseTransferQueue
from vllm.distributed.lwd.lwd_types import ConnectionId, LwdTransferRequest

from vllm_ascend.distributed.lwd_data_plane.hixl.lwd_hixl_transfer_queue import (
    LwdHixlTransferQueue,
)
from vllm_ascend.distributed.lwd_data_plane.lwd_transfer_queue import LwdTransferQueue


def _queue_class() -> type[LwdBaseTransferQueue]:
    """Select the host queue without ever falling back to HCCL."""
    from vllm.distributed.lwd.host.lwd_host_channels import lwd_data_plane_comm

    comm = lwd_data_plane_comm()
    if comm == "hixl":
        from vllm_ascend.distributed.lwd_data_plane.hixl.lwd_hixl_transfer_queue import (
            LwdHixlTransferQueue,
        )

        return LwdHixlTransferQueue
    if comm != "host":
        return LwdTransferQueue
    from vllm.distributed.lwd.host.lwd_host_transfer_queue import LwdHostTransferQueue

    return LwdHostTransferQueue


class LwdDataPlane(LwdBaseDataPlane):
    def reset_connection(self, connection: ConnectionId) -> None:
        from vllm.distributed.lwd.host.lwd_host_channels import lwd_data_plane_comm

        if lwd_data_plane_comm() == "hixl":
            self.abort_connection(
                connection,
                RuntimeError("[LWD] HIXL session replaced its data-plane queues"),
            )
        super().reset_connection(connection)

    def _make_queue(self, request: LwdTransferRequest) -> LwdBaseTransferQueue:
        queue_class = _queue_class()
        if issubclass(queue_class, LwdHixlTransferQueue):
            from vllm_ascend.distributed.lwd_data_plane.hixl.lwd_hixl_runtime import (
                lwd_get_hixl_runtime,
            )

            peer = lwd_get_hixl_runtime().peer(request.connection)
            return queue_class(request.connection, request.channel, request.op, peer)
        if issubclass(queue_class, LwdTransferQueue):
            return queue_class(request.connection, request.channel, request.op)
        return queue_class(
            request.connection,
            request.channel,
            request.op,
            device="npu",
        )


def lwd_get_data_plane() -> LwdDataPlane:
    return LwdDataPlane.instance()
