# SPDX-License-Identifier: Apache-2.0
"""Direct 2-GPU NVLink P2P IPC communicator for Hy4-flash SM70 DCP=2."""

import os

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_DCP_P2P_BUF_BYTES = 2 * 1024 * 1024
_DCP_P2P_MAX_ROWS = 32


def init_dcp_p2p(dcp_group: GroupCoordinator | None) -> tuple[int, int] | None:
    """Lazily allocate & zero the 2-GPU NVLink IPC buffer for DCP=2 (must be called outside graph capture)."""
    if dcp_group is None or dcp_group.world_size != 2:
        return None
    cached = getattr(dcp_group, "_hy4_dcp_p2p_ptrs", None)
    if cached is not None:
        return cached if cached != (0, 0) else None
    if (
        os.environ.get("HY4_DCP_P2P", "1") == "0"
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability(70)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    try:
        tp_comm = get_tp_group().device_communicator
        ca = getattr(tp_comm, "ca_comm", None)
        if ca is None or ca.disabled or not ca.fully_connected:
            dcp_group._hy4_dcp_p2p_ptrs = (0, 0)
            return None
        from .f7_attn import load_hy4_f7_attn_operator

        load_hy4_f7_attn_operator("dcp_p2p_zero_sm70")
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )

        ptrs = CustomAllreduce.create_shared_buffer(
            _DCP_P2P_BUF_BYTES, group=dcp_group.cpu_group
        )
        dcp_rank = dcp_group.rank_in_group
        torch.ops.hy4_f7_attn.dcp_p2p_zero_sm70(int(ptrs[dcp_rank]))
        dist.barrier(group=dcp_group.cpu_group)
        pair = (int(ptrs[0]), int(ptrs[1]))
        dcp_group._hy4_dcp_p2p_ptrs = pair
        logger.info_once(
            "Hy4 SM70 direct 2-GPU NVLink P2P enabled for DCP=2 (buf=%d KiB)",
            _DCP_P2P_BUF_BYTES // 1024,
        )
        return pair
    except Exception as exc:
        logger.warning_once("Hy4 SM70 DCP P2P init failed, falling back to NCCL: %s", exc)
        dcp_group._hy4_dcp_p2p_ptrs = (0, 0)
        return None


def get_dcp_p2p_ptrs(dcp_group: GroupCoordinator | None) -> tuple[int, int] | None:
    if dcp_group is None or dcp_group.world_size != 2:
        return None
    cached = getattr(dcp_group, "_hy4_dcp_p2p_ptrs", None)
    if cached is not None:
        return cached if cached != (0, 0) else None
    if torch.cuda.is_current_stream_capturing():
        return None
    return init_dcp_p2p(dcp_group)


def dcp_allgather_q(q: torch.Tensor, dcp_group: GroupCoordinator) -> torch.Tensor:
    """Gather q [B, 8, 576] -> [B, 16, 576] over direct NVLink P2P when eligible."""
    q_c = q if q.is_contiguous() else q.contiguous()
    ptrs = get_dcp_p2p_ptrs(dcp_group)
    if (
        ptrs is not None
        and q_c.is_cuda
        and q_c.dtype == torch.float16
        and q_c.dim() == 3
        and 1 <= q_c.shape[0] <= _DCP_P2P_MAX_ROWS
        and q_c.shape[1] == 8
        and q_c.shape[2] == 576
        and hasattr(torch.ops.hy4_f7_attn, "dcp_p2p_allgather_q_sm70")
    ):
        out = q_c.new_empty((q_c.shape[0], 16, 576))
        torch.ops.hy4_f7_attn.dcp_p2p_allgather_q_sm70(
            q_c, out, ptrs[0], ptrs[1], dcp_group.rank_in_group
        )
        return out
    return dcp_group.all_gather(q_c, dim=1)
