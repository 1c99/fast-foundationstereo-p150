# C-Fast-FoundationStereo on Tenstorrent p150a: validation

Accuracy check v2 results, every row with its numbers, and the method in plain words: [ACCURACY.md](ACCURACY.md). The pre-registration is [GATES_PREREG.md](GATES_PREREG.md); its disclosed deviations are in [GATES_DEVIATIONS.md](GATES_DEVIATIONS.md).

The release ships the accuracy check v2 evidence (`packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/`), the frozen bounds and the reference manifest. The reference tensors, and the input data they were computed from, are not part of the release.
Host tests that need those files are reported as skipped, with the missing path in the reason.
