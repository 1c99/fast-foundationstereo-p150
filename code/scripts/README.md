# Scripts

| script | runs on | what it does |
| --- | --- | --- |
| `tao_ref.py` | CPU | loads NVIDIA TAO's FastFoundationStereo (Apache-2.0) from a pinned checkout, with stage taps |
| `make_refs.py` | CPU | ref_fp32 and ref_bf16 of every stage tap for the gate and held-out ETH3D splits, and their v2 manifest |
| `check_host_model.py` | CPU | this package's fp32 model against the TAO reference, every stage tap |
| `op_probe.py` | p150 | every device op against its CPU op on random inputs of the network's shapes |
| `conv3d_sweep.py` | p150 | conv3d blocking sweep for the heaviest conv3d shapes |
| `device_run.py` | p150 | the device model on ETH3D scenes against the fp32 model, every tap, with per-stage times |
| `cleanroom_v2.py` | p150, then CPU | the pre-registered v2 gate run: device outputs, negative controls, scoring |
| `bench.py` | p150 | trace == eager on the gate split and the traced speed per profile |
| `profile_ops.py` | p150, then any | device op profile of one forward under `python -m tracy`, and its summary by op code and model stage |
| `capture_geo_sources.py` | p150 | the fused geo-lookup kernel's real inputs per gate scene (`FFS_GEO_CAP`) |
| `time_lookup_kernel.py` | p150, then any | the fused geo-lookup kernel's device time alone, and its traced replay wall time |
| `profile_summary.py` | any | the non-passing rows and controls of a v2 results file |
| `eth3d.py` | any | the pre-registered ETH3D splits and readers |
| `make_samples.py` | CPU | renders the shipped synthetic pair and its fp32 reference |
| `make_demo.py` | p150 or CPU | renders the synthetic pair, its ground truth and the disparity into `media/` |
| `fetch_samples.sh` | any | fetches and checks the ETH3D two-view training scenes |
| `container_smoke.sh` | amd64 + Docker + p150 | serves the built container and runs the smoke test |
