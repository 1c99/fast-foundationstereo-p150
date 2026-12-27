"""Precision profiles of the device backend.

`fidelity` is the math fidelity of every conv, deconv and linear built while the network part is the backbone: the
feature backbone, stem_2, proj_cmb, the cost filtering and the classifier. `refine_fidelity` covers every layer
built while the part is the refinement; that includes the cost filtering's deconv3d phase convs, which are built at
the first forward, after the refinement has begun. Layer norms, softmaxes, the attention and volume products, the
soft-argmin and the geo lookup are pinned to HiFi4 in every profile. Both profiles keep fp32 accumulation, and the
running disparity, the lookup grids and the soft-argmin in fp32.

`front` is the backbone, the cost volume, the cost filtering and the classifier: "split" keeps its activations in
fp32 and runs every conv and matmul on the bf16 halves of activations and weights (tt/split.py) at a fixed HiFi4,
whatever `fidelity` says; "bf16" keeps bf16 activations and weights. The context convs and the refinement are bf16
in both.

`fast` is the default profile and `accurate` is the slower, higher-precision one. `fast` ran its front at HiFi2 up to
release 0.3.0; it now has the settings that release 0.3.0 called `accurate`, and `accurate` is the split front.
The two profiles differ only in `front`. The accuracy result on record stays FAIL. The
HiFi4 setting was checked on fresh scenes; the result is
packaging/evidence/p150/wavefive-r7-9700x/prereg-fast-fresh-2026-12-26/results.json and its known limit is in
CHANGELOG.md. The pre-registration itself is kept in the development record (sha256
0e7bafabc59dacb5527321777ed78da635068f9c1c2722efc2e4d9f74f0149ca) because it lists per-scene figures.
bfloat8_b weights were measured on the p150 and dropped:
no faster (265 against 266 ms per traced pair) and their traced output differed from the eager one."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    weight_dtype: str          # backbone and cost-filtering conv / matmul weights
    fidelity: str
    refine_weight_dtype: str   # update block weights
    refine_fidelity: str
    front: str = "bf16"        # "split" or "bf16", see above


PROFILES = {
    "accurate": Profile("accurate", "bfloat16", "HiFi4", "bfloat16", "HiFi4", front="split"),
    "fast": Profile("fast", "bfloat16", "HiFi4", "bfloat16", "HiFi4"),
}
DEFAULT_PROFILE = "fast"
