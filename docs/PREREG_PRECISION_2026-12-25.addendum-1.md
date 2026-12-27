# Addendum 1 to PREREG_PRECISION_2026-12-25.md: stricter checks in the runner

Status: written and committed on 2026-12-24 at about 19:17 KST, after a read-only review of `e37f8c1..2316e40` by
OpenAI Codex and before any device output exists for a fresh scene. The pre-registration itself is not edited. It
changes no hypothesis, sample, rule, bound or criterion; it only makes the runner refuse or mark INCONCLUSIVE what
the pre-registration already excludes.

## What had run at 2316e40 when this was written

- The fresh references (CPU, still running; their manifest records `port_commit` `2316e40`).
- The gate-split device runs of section 4 step 3, 17:51 to 17:53 KST: base `fast` (hashes), new `accurate` with the
  trace check and the controls, new `fast` (hashes). They are kept: the device code (`code/tt_ffs/` outside its
  tests) is the same at `2316e40` and at this commit, and the runner's device steps (`run_scenes`, `trace_check`,
  `cmd_device` apart from the refusal below, `cmd_speed`) are unchanged. None of them has been scored.

## The changes (Codex findings 1 to 4)

1. **Precedence.** A reference that fails its manifest, a scored bound that differs from the committed one, or a run
   that fails item 2 makes the verdict INCONCLUSIVE, even if a row would FAIL. Section 4 step 4 already says such
   rows are INCONCLUSIVE; the runner had let a FAIL row take precedence.
2. **Run identity.** `score` checks every device record: a clean tree; `base` at `e37f8c1`; `new` at a commit whose
   `code/tt_ffs/`, tests aside, equals `2316e40`'s; the full scene list of its split; the file name matching the
   record; and, for fresh-scene runs, a run time after the fresh bounds' `computed_at`. `device` refuses a
   fresh-scene run while `refs/bounds.fresh.json` does not exist.
3. **Complete gate runs.** The `fast` gate hash comparison of C3 counts only full gate-split runs (item 2's scene
   check), not a `--limit` dry run.
4. **Controls.** C4 needs exactly N1, N2 and N3, each on the full gate split.

Codex finding 5 (wording) concerns the message of `af302bd`, which says the recorded FAIL stands "until a
pre-registered run on fresh scenes says otherwise". That is wrong: the 2026-12-15 FAIL stays on record whatever this
run shows (pre-registration section 1). Commit messages are not rewritten; this addendum and the result record the
correction.
