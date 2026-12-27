"""The whole forward as one metal trace on command queue 0, for the fixed input size.

    net = TracedFFS(model, ops)      # model built on `ops` (TTOps) of a device opened with a trace region
    net.capture(left, right)         # one eager forward compiles every program and fills the constant caches
    disp = net(left, right)          # host copy into the persistent inputs, execute_trace, read the disparity

`left` and `right` are normalised channels-last [1, H, W, 3] fp32 torch tensors.
"""

from __future__ import annotations

import ttnn

CQ = 0


class TracedFFS:
    """The inputs live on the device as row-major [1, 1, H*W, 3] in the ops' input dtype (bf16, or fp32 in the split
    profile; a tenth of the bytes of the tiled form, and no host tilize); the trace tilizes them, runs the model and reshapes the disparity to [1, 1, H, W], so the read-back
    is the H*W values alone."""

    def __init__(self, model, ops):
        self.model, self.ops = model, ops
        self.inputs = self.output = self.trace_id = self.shape = None

    def _host(self, x):
        return ttnn.from_torch(x.float().reshape(1, 1, -1, x.shape[-1]), dtype=self.ops.input_dtype,
                               layout=ttnn.ROW_MAJOR_LAYOUT)

    def _forward(self):
        from .ops import DT
        B, H, W, C = self.shape
        lt, rt = (DT(ttnn.to_layout(t, ttnn.TILE_LAYOUT), self.shape) for t in self.inputs)
        out = self.model(lt, rt)
        return ttnn.reshape(out.t, (1, 1, H, W))

    def eager(self, left, right):
        """One untraced forward on fresh device inputs, the disparity as fp32 [1, H, W]."""
        o = self.ops
        return o.download(self.model(o.upload(left), o.upload(right))).reshape(tuple(left.shape[:3]))

    def capture(self, left, right):
        o, dev = self.ops, self.ops.device
        self.shape = tuple(left.shape)
        self.eager(left, right)
        self.inputs = tuple(ttnn.to_device(self._host(x), dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                            for x in (left, right))
        self._forward()
        o.sync()
        self.trace_id = ttnn.begin_trace_capture(dev, cq_id=CQ)
        try:
            self.output = self._forward()
        finally:
            ttnn.end_trace_capture(dev, self.trace_id, cq_id=CQ)
        o.sync()

    def write_inputs(self, left, right):
        for src, dst in zip((left, right), self.inputs):
            ttnn.copy_host_to_device_tensor(self._host(src), dst, cq_id=CQ)

    def replay(self, blocking: bool = True):
        ttnn.execute_trace(self.ops.device, self.trace_id, cq_id=CQ, blocking=blocking)

    def __call__(self, left, right):
        self.write_inputs(left, right)
        self.replay()
        B, H, W, _ = self.shape
        return ttnn.to_torch(self.output).float().reshape(B, H, W)

    def close(self):
        if self.trace_id is not None:
            ttnn.release_trace(self.ops.device, self.trace_id)
            self.trace_id = None
