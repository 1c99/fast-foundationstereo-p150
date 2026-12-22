"""C-Fast-FoundationStereo (nvidia/c-fast-foundationstereo) stereo disparity on one Tenstorrent Blackhole p150.

`FastFoundationStereo` loads on first access, so importing the package (and the server app) imports no torch."""

__version__ = "0.3.0"
PACKAGE_REPO = "1c99/fast-foundationstereo-p150"

__all__ = ["FastFoundationStereo", "PACKAGE_REPO", "__version__"]


def __getattr__(name: str):
    if name == "FastFoundationStereo":
        from tt_ffs import api

        return api.FastFoundationStereo
    raise AttributeError(f"module 'tt_ffs' has no attribute {name!r}")
