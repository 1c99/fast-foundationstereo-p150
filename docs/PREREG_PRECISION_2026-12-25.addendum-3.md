# Addendum 3 to PREREG_PRECISION_2026-12-25.md: the score step without the RAM lock

Status: written and committed on 2026-12-24 at about 20:26 KST, after the device runs (20:22 to 20:24) and before
the score step has run. Procedure only: the score is a fixed function of the committed code, the references, the
bounds and the device outputs, whatever memory limit it runs under. No hypothesis, sample, rule, bound or criterion
changes, and no device output has been looked at beyond the run logs (timings, the trace-equals-eager line).

The score step waited behind the same RAM-lock holder as in addendum 2 (held since 18:10, three jobs queued). It
now runs in a 12 GB memory scope without the lock, as the run rules allow at or under 12 GB. Its largest stage loads
the same amount as the bounds step's (one device and one fp32 volume instead of a bf16 and an fp32 volume, with
e_ref already computed), and the bounds step peaked at 10.4 GB resident (`/usr/bin/time -v`). If it is killed for
memory, it is rerun under the lock as first written.
