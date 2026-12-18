"""Precision profiles of the device backend. `accurate` runs every conv and matmul at HiFi4; `fast` runs the backbone
and cost-filtering convs and matmuls at HiFi2. Both keep bf16 weights and fp32 accumulation, and the running
disparity, the lookup grids and the soft-argmin in fp32. bfloat8_b weights were measured on the p150 and dropped:
no faster (265 against 266 ms per traced pair) and their traced output differed from the eager one."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    weight_dtype: str          # backbone and cost-filtering conv / matmul weights
    fidelity: str
    refine_weight_dtype: str   # update block weights
    refine_fidelity: str


PROFILES = {
    "accurate": Profile("accurate", "bfloat16", "HiFi4", "bfloat16", "HiFi4"),
    "fast": Profile("fast", "bfloat16", "HiFi2", "bfloat16", "HiFi4"),
}
DEFAULT_PROFILE = "accurate"
