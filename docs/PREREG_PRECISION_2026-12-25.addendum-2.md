# Addendum 2 to PREREG_PRECISION_2026-12-25.md: the bounds step without the RAM lock

Status: written and committed on 2026-12-24 at about 20:20 KST, after the fresh references finished (19:26) and
before the bounds step or any fresh-scene device run. Procedure only: no hypothesis, sample, rule, bound or
criterion changes, and the bounds are a fixed function of the references whatever memory limit they run under.

Section 4 step 4 put the bounds step under `~/.ram.lock` in a 24 GB scope. The lock has been held since 18:10 by
another session's reference job, with three more jobs queued, so the bounds step would wait for hours and hold up the
card runs behind it. The bounds step therefore runs in a 12 GB memory scope without the lock, which the run rules
allow for jobs that stay at or under 12 GB. Its largest stage (the volume, two tensors of 9 x 32 x 48 x 120 x 160)
peaked at 10.8 GB resident in a stand-in PCC on the Mac (`metrics.pcc` on random tensors of that size). If it is
killed for memory, it is rerun under the lock as first written. The score step stays as pre-registered (under
`~/.ram.lock`, 24 GB scope).
