"""Open the p150 for this port: worker or ETH dispatch as tt_med_common resolves it, a larger L1_SMALL region
(every conv2d keeps its sliding-window tables there, and the network has about 60 conv2d layers), and an optional
trace region."""

from __future__ import annotations

import contextlib

from .._vendor.tt_med_common.device import resolve_dispatch

L1_SMALL_SIZE = 1 << 17


@contextlib.contextmanager
def open_device(device_id: int = 0, trace_region_size: int = 0, dispatch: str | None = None):
    import ttnn

    kwargs = {"device_id": device_id, "l1_small_size": L1_SMALL_SIZE}
    if trace_region_size:
        kwargs["trace_region_size"] = trace_region_size
    if resolve_dispatch(dispatch) == "eth":
        kwargs["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    device = ttnn.open_device(**kwargs)
    try:
        yield device
    finally:
        ttnn.close_device(device)
