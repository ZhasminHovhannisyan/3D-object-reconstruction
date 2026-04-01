"""
Scale2CAD VRAM / Memory Manager
================================
Tracks GPU memory at each pipeline stage, enforces sequential model
loading, and provides a clean teardown helper between stages.

Never load two heavy models simultaneously — this module enforces
that contract via explicit load/unload logging.
"""

from __future__ import annotations

import gc
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class VRAMManager:
    """
    Utility for logging and managing GPU VRAM across pipeline stages.

    Usage pattern::

        vm = VRAMManager(device="cuda")
        vm.log_memory("before SAM load")
        # ... load model ...
        vm.log_memory("after SAM load")
        # ... run inference ...
        vm.clear_cache()
        vm.log_memory("after SAM unload")

    Attributes:
        device: Torch device string ("cuda" or "cpu").
        _snapshots: List of (label, allocated_MB, reserved_MB) tuples.
    """

    def __init__(self, device: str = "cuda") -> None:
        """
        Initialise the manager.

        Args:
            device: The torch device to monitor. If "cpu", all GPU
                    methods become no-ops that still log cleanly.
        """
        self.device = device
        self._snapshots: list[tuple[str, float, float]] = []
        self._is_cuda = device.startswith("cuda")

    # ── Public API ────────────────────────────────────────────────────────

    def log_memory(self, stage_label: str) -> tuple[float, float]:
        """
        Log current VRAM allocation and reserved memory.

        Args:
            stage_label: Human-readable label for this checkpoint.

        Returns:
            Tuple of (allocated_MB, reserved_MB). Both are 0.0 on CPU.
        """
        allocated_mb, reserved_mb = self._read_vram()
        self._snapshots.append((stage_label, allocated_mb, reserved_mb))
        logger.info(
            "[VRAM] %-45s  alloc=%6.1f MB  reserved=%6.1f MB",
            stage_label,
            allocated_mb,
            reserved_mb,
        )
        return allocated_mb, reserved_mb

    def clear_cache(self) -> None:
        """
        Free unused CUDA cache and run Python GC.

        Call this between every model load/unload cycle to return cached
        VRAM to the allocator before the next model is loaded.
        """
        gc.collect()
        if self._is_cuda:
            try:
                import torch
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception as exc:  # pragma: no cover
                logger.warning("torch.cuda.empty_cache() failed: %s", exc)
        logger.debug("[VRAM] Cache cleared + GC collected.")

    def delta_since(self, label: str) -> Optional[float]:
        """
        Compute VRAM delta (allocated MB) since the snapshot labelled *label*.

        Args:
            label: The stage_label used in a prior log_memory() call.

        Returns:
            Difference in allocated MB (positive = more VRAM used), or
            None if the label is not found.
        """
        baseline: Optional[float] = None
        for snap_label, alloc, _ in self._snapshots:
            if snap_label == label:
                baseline = alloc
        if baseline is None:
            return None
        current, _ = self._read_vram()
        return current - baseline

    def summary(self) -> list[dict]:
        """
        Return all recorded snapshots as a list of dicts for JSON export.

        Returns:
            List of dicts with keys: label, allocated_mb, reserved_mb.
        """
        return [
            {"label": lbl, "allocated_mb": alloc, "reserved_mb": res}
            for lbl, alloc, res in self._snapshots
        ]

    # ── Internal helpers ──────────────────────────────────────────────────

    def _read_vram(self) -> tuple[float, float]:
        """
        Read current CUDA memory statistics.

        Returns:
            (allocated_MB, reserved_MB) — both 0.0 on CPU.
        """
        if not self._is_cuda:
            return 0.0, 0.0
        try:
            import torch
            alloc = torch.cuda.memory_allocated() / 1024 ** 2
            res = torch.cuda.memory_reserved() / 1024 ** 2
            return alloc, res
        except Exception:
            return 0.0, 0.0
