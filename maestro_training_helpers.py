"""
maestro_training_helpers.py - PRO release (v2.0)
=================================================

Drop-in replacement for the inline MaestroLinear class in
gist_multi_agent.py. Three things change vs. the v1 implementation:

1. **Persistent shared client.** Every MaestroLinear instance points at
   the same MaestroUnifiedClient (process-global, returned by
   ``maestro_unified_client.get_default_client``). The v1 code created
   one client *per layer* and each call opened a brand-new pipe handle.
   On a 6-model training run that was the dominant cost.

2. **Server-side weight caching.** A weight tensor is uploaded *once* via
   ``client.store_tensor(weight)`` and re-used by its id on every
   forward pass. Backward is unchanged - it runs on the local torch
   tensors. When the optimiser updates the weight (parameter version
   bumps), MaestroLinear invalidates the cached id and re-uploads.

3. **Remote endpoint support.** Use ``MAESTRO_ENDPOINT=tcp://host:port``
   and ``MAESTRO_AUTH_TOKEN=...`` to offload to a remote daemon (e.g.
   workstation -> server). No code change at the call site.

Usage from gist_multi_agent.py
------------------------------

Replace the inline ``MaestroMatMulFunction`` / ``MaestroLinear`` classes
with::

    from maestro_training_helpers import MaestroLinear, replace_linear_with_maestro

    # in MultiGISTAgent._enable_maestro_cpu:
    def _enable_maestro_cpu(self):
        replace_linear_with_maestro(self.model)

That's it. Everything else stays the same.

Falling back gracefully
-----------------------

If the daemon can't be reached or the import fails, MaestroLinear silently
behaves like a normal ``torch.nn.Linear``. Training keeps working - just
without acceleration.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Optional

import numpy as np
import torch

try:
    from maestro_unified_client import (
        MaestroUnifiedClient,
        get_default_client,
        close_default_client,
    )
    _CLIENT_AVAILABLE = True
except ImportError:
    MaestroUnifiedClient = None  # type: ignore
    get_default_client = None    # type: ignore
    close_default_client = None  # type: ignore
    _CLIENT_AVAILABLE = False

logger = logging.getLogger("maestro_helpers")


# ---------------------------------------------------------------------------
# Autograd function
# ---------------------------------------------------------------------------

class _MaestroCachedMatMul(torch.autograd.Function):
    """Forward goes through the daemon (cached weight via tensor_id).
    Backward stays local because gradient flow does not need to round-trip."""

    @staticmethod
    def forward(ctx, x, weight, bias, client, weight_tensor_id):
        # x:      [B, in_features]   (already flattened to 2-D)
        # weight: [out_features, in_features]   (cached on daemon as weight.T)
        # weight_tensor_id: id of weight.T stored on the daemon
        # bias:   [out_features] or None

        ctx.save_for_backward(x, weight, bias)
        ctx.client = client  # not a tensor, won't be backproped

        x_np = x.detach().to(torch.float32).contiguous().cpu().numpy()
        out_np = client.compute_matmul_cached(
            x_np, B_tensor_id=int(weight_tensor_id),
            N=int(weight.shape[0]),
        )
        out = torch.from_numpy(out_np).to(x.dtype)
        if bias is not None:
            out = out + bias.detach().to(out.device).to(out.dtype).unsqueeze(0)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        # grad_x      = grad_output @ weight       weight:[out, in] -> grad_x:[B, in]
        # grad_weight = grad_output.T @ x          -> [out, in]
        grad_x = grad_output @ weight
        grad_weight = grad_output.t() @ x
        grad_bias = grad_output.sum(dim=0) if bias is not None else None
        return grad_x, grad_weight, grad_bias, None, None


# ---------------------------------------------------------------------------
# MaestroLinear
# ---------------------------------------------------------------------------

class MaestroLinear(torch.nn.Module):
    """nn.Linear-compatible layer that runs forward through the Maestro
    daemon when running on CPU, and falls back to torch otherwise."""

    # Class-level: every instance shares one client and one cleanup hook
    _client_singleton: Optional[MaestroUnifiedClient] = None
    _client_singleton_lock = threading.Lock()
    _registered_atexit = False

    def __init__(self, in_features: int, out_features: int,
                 bias: bool = True, *, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(
            torch.empty(out_features, in_features, dtype=dtype))
        if bias:
            self.bias = torch.nn.Parameter(torch.empty(out_features, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

        # Server-side weight handle. Invalidated whenever the weight's
        # in-memory version (torch internal counter) changes.
        self._cached_tensor_id: Optional[int] = None
        self._cached_version:   int           = -1
        self._cache_attempts:   int           = 0
        self._cache_disabled:   bool          = False

    # ----------------------------------------------------------- parameter init
    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.bias, -bound, bound)

    # ------------------------------------------------------------------- client
    @classmethod
    def _client(cls) -> Optional[MaestroUnifiedClient]:
        if not _CLIENT_AVAILABLE:
            return None
        with cls._client_singleton_lock:
            if cls._client_singleton is not None:
                return cls._client_singleton
            c = get_default_client()
            if c is None:
                logger.warning(
                    "MaestroLinear: daemon unreachable - falling back to torch")
                return None
            cls._client_singleton = c
            if not cls._registered_atexit:
                import atexit
                atexit.register(close_default_client)
                cls._registered_atexit = True
            logger.info("MaestroLinear: using daemon at %s", c.endpoint)
            return c

    # ------------------------------------------------------------ cache control
    def _ensure_weight_cached(self, client: MaestroUnifiedClient) -> Optional[int]:
        """Upload weight to the daemon if not already cached. Returns the
        tensor_id, or None if caching is permanently disabled for this
        layer (e.g. after repeated failures)."""
        if self._cache_disabled:
            return None
        version = int(self.weight._version)
        if (self._cached_tensor_id is not None and
                version == self._cached_version):
            return self._cached_tensor_id
        # (Re)upload: B in our protocol is weight.T (in_features, out_features)
        try:
            wT = (self.weight.detach()
                              .to(torch.float32)
                              .contiguous()
                              .cpu()
                              .numpy()
                              .T
                              .copy())   # ensure row-major after transpose
            if self._cached_tensor_id is not None:
                try: client.drop_tensor(self._cached_tensor_id)
                except Exception: pass
            new_id = client.store_tensor(wT)
            self._cached_tensor_id = new_id
            self._cached_version   = version
            self._cache_attempts   = 0
            return new_id
        except Exception as exc:
            self._cache_attempts += 1
            logger.debug("weight upload failed (attempt %d): %s",
                         self._cache_attempts, exc)
            if self._cache_attempts >= 3:
                logger.warning(
                    "MaestroLinear: too many upload failures - disabling cache "
                    "on this layer (continuing with torch fallback)")
                self._cache_disabled = True
            return None

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GPU path: never go through the daemon
        if x.device.type != "cpu":
            out = x @ self.weight.t()
            if self.bias is not None:
                out = out + self.bias
            return out

        client = self._client()
        if client is None:
            out = x @ self.weight.t()
            if self.bias is not None:
                out = out + self.bias
            return out

        # Try cached path
        tid = self._ensure_weight_cached(client)
        if tid is None:
            # Daemon up but cache failed; fall back to torch (not the v1
            # full-weight-sent-every-call path)
            out = x @ self.weight.t()
            if self.bias is not None:
                out = out + self.bias
            return out

        orig_shape = x.shape
        x_flat = x.reshape(-1, x.shape[-1])
        try:
            out_flat = _MaestroCachedMatMul.apply(
                x_flat, self.weight, self.bias, client, tid)
        except Exception as exc:
            logger.debug("daemon matmul failed, falling back: %s", exc)
            # Invalidate cache, daemon may have lost the tensor
            self._cached_tensor_id = None
            self._cached_version   = -1
            out_flat = x_flat @ self.weight.t()
            if self.bias is not None:
                out_flat = out_flat + self.bias
        return out_flat.reshape(*orig_shape[:-1], -1)

    # ----------------------------------------------------------------- cleanup
    def _drop_remote_cache(self):
        client = self._client()
        if client is None or self._cached_tensor_id is None:
            return
        try: client.drop_tensor(self._cached_tensor_id)
        except Exception: pass
        self._cached_tensor_id = None
        self._cached_version   = -1


# ---------------------------------------------------------------------------
# Drop-in replacement helpers
# ---------------------------------------------------------------------------

def replace_linear_with_maestro(module: torch.nn.Module,
                                only_if_cpu: bool = True) -> int:
    """Recursively swap every nn.Linear in `module` for a MaestroLinear that
    shares weight tensors with the original layer. Returns the count of
    replaced layers.

    Compatible with the v1 _replace_linear_with_maestro signature in
    gist_multi_agent.py; just call this instead.
    """
    if not _CLIENT_AVAILABLE:
        logger.info("maestro_unified_client not importable - skipping")
        return 0

    # Probe daemon once
    c = get_default_client()
    if c is None:
        logger.warning("Maestro daemon unreachable - leaving model unchanged")
        return 0

    n_replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear) and not isinstance(child, MaestroLinear):
            if only_if_cpu and child.weight.device.type != "cpu":
                continue
            new_layer = MaestroLinear(
                child.in_features, child.out_features,
                bias=child.bias is not None,
                dtype=child.weight.dtype)
            with torch.no_grad():
                new_layer.weight.copy_(child.weight)
                if child.bias is not None and new_layer.bias is not None:
                    new_layer.bias.copy_(child.bias)
            setattr(module, name, new_layer)
            n_replaced += 1
            logger.debug("  replaced %s -> MaestroLinear", name)
        else:
            n_replaced += replace_linear_with_maestro(child, only_if_cpu)
    return n_replaced


def restore_torch_linear(module: torch.nn.Module) -> int:
    """Inverse: replace every MaestroLinear with a regular nn.Linear (useful
    before .state_dict()-saving to a v1-compatible checkpoint)."""
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, MaestroLinear):
            new = torch.nn.Linear(child.in_features, child.out_features,
                                  bias=child.bias is not None)
            new.weight = torch.nn.Parameter(child.weight.data.clone())
            if child.bias is not None:
                new.bias = torch.nn.Parameter(child.bias.data.clone())
            child._drop_remote_cache()
            setattr(module, name, new)
            n += 1
        else:
            n += restore_torch_linear(child)
    return n


def maestro_cleanup(module: torch.nn.Module) -> None:
    """Drop all server-side tensor caches owned by MaestroLinears under
    `module`. Call this before unloading a model so the daemon doesn't
    accumulate stale tensors."""
    for child in module.modules():
        if isinstance(child, MaestroLinear):
            child._drop_remote_cache()


__all__ = [
    "MaestroLinear",
    "replace_linear_with_maestro",
    "restore_torch_linear",
    "maestro_cleanup",
]
