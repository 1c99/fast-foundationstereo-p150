"""conv3d blocking sweep on the p150 for the network's heaviest conv3d shapes (development tool).

    flock ~/.p150.lock python code/scripts/conv3d_sweep.py
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SHAPES = [  # (cin, cout, kernel, padding, input dhw)
    (32, 32, (3, 3, 3), (1, 1, 1), (48, 120, 160)),
    (64, 64, (17, 1, 1), (8, 0, 0), (24, 60, 80)),
    (32, 64, (1, 3, 3), (0, 1, 1), (24, 60, 80)),
]


def main():
    import ttnn

    from tt_ffs.tt.device import open_device
    with open_device() as dev:
        grid = dev.compute_with_storage_grid_size()
        kcfg = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
                                                      math_approx_mode=False, fp32_dest_acc_en=True,
                                                      packer_l1_acc=False)
        for cin, cout, k, pad, dhw in SHAPES:
            x = ttnn.from_torch(torch.randn(1, *dhw, cin), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                device=dev)
            w = torch.randn(cout, cin, *k) * 0.05
            b = ttnn.from_torch(torch.zeros(1, cout), device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            out = tuple(i + 2 * p - kk + 1 for i, kk, p in zip(dhw, k, pad))
            best = None
            for cin_b, cout_b, (tb, hb, wb) in itertools.product(
                    [c for c in (32, 64, 128) if cin % c == 0], [c for c in (32, 64, 128) if cout % c == 0],
                    [(1, 4, 16), (1, 8, 16), (2, 4, 16), (1, 2, 32), (1, 4, 32), (2, 8, 16), (4, 4, 16), (1, 16, 16),
                     (2, 4, 32), (4, 8, 8), (1, 8, 32), (8, 4, 8)]):
                if tb > out[0] or hb > out[1] or wb > out[2]:
                    continue
                try:
                    wp = ttnn.experimental.prepare_conv3d_weights(weight_tensor=ttnn.from_torch(w, dtype=ttnn.bfloat16),
                                                                 groups=1, C_in_block=cin_b, alignment=32, device=dev)
                    cfg = ttnn.Conv3dConfig(weights_dtype=ttnn.bfloat16, output_layout=ttnn.ROW_MAJOR_LAYOUT,
                                            T_out_block=tb, H_out_block=hb, W_out_block=wb, C_in_block=cin_b,
                                            C_out_block=cout_b, compute_with_storage_grid_size=grid)
                    run = lambda: ttnn.experimental.conv3d(input_tensor=x, weight_tensor=wp, device=dev, bias_tensor=b,
                                                           dtype=ttnn.bfloat16, output_channels=cout, kernel_size=k,
                                                           stride=(1, 1, 1), padding=pad, config=cfg,
                                                           compute_kernel_config=kcfg,
                                                           memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    run()
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    for _ in range(3):
                        run()
                    ttnn.synchronize_device(dev)
                    ms = (time.perf_counter() - t0) / 3 * 1e3
                except Exception as e:  # noqa: BLE001 -- a sweep skips configurations the op refuses
                    print(cin, cout, k, cin_b, cout_b, (tb, hb, wb), "ERR", str(e).splitlines()[0][:120], flush=True)
                    continue
                print(cin, cout, k, cin_b, cout_b, (tb, hb, wb), f"{ms:.3f} ms", flush=True)
                if best is None or ms < best[0]:
                    best = (ms, cin_b, cout_b, (tb, hb, wb))
            print("BEST", cin, cout, k, dhw, best, flush=True)


if __name__ == "__main__":
    main()
