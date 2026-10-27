# Literary trial dictation — "Warren Pryce" (clockmaker)

**Status as of 2026-10-08: DONE.** Full audio batch generated in Charon's voice (12 speeds, 3-round outlier sweep run, 358/360 line/speed combos within target), spliced into `index.html` as dictation #18 (`kind: 'literary'`, key `literary_warren_pryce`), and live-verified in browser: correct line count, real 200 OK audio playback, "Narrator Speaking" label, no Q./A. chips, 100% grading pass on an exact-match paste, all 91 citations rendering explain-first with correct rule/page. See HANDOFF.md §1 for full narrative/history.

## Files here
- `story.txt` — the source prose, one paragraph per line, double-spaced-after-period convention NOT yet applied (that's a display-only convention added when spliced into `index.html`'s TRANSCRIPT array, see CLAUDE.md §4).
- `transcript.json` — the same content split into 30 sentence-level lines (`{"line_num", "speaker": "witness", "text"}` — every line uses the `witness` speaker key internally, since there's no attorney/witness alternation; `index.html`'s new `narrator`/`judge` display-label mechanism relabels it for display).
- `citations.json` — full per-punctuation-mark rule citations, keyed by 0-indexed line, same shape as the `*_RULE_CITATIONS` objects in `index.html`. 91/91 marks cited, 0 rule-verification errors against the real style-guide JSON (verified 2026-10-08).

## What's NOT done yet
1. **Audio generation is blocked on a rate-calibration fix, not yet fully applied.** Default rate=1.0 for continuous (non-Q&A) reading produces ~32% dead air from the padding/chunking system fighting a mismatched native-pace assumption (see HANDOFF.md's 2026-10-08 entries for the full measured diagnosis). A fix (rate=0.75 instead of 1.0) was tested and confirmed by ear **on Achernar, at 140wpm only, on one test paragraph** — not yet applied to the full piece, not yet checked across the rest of the speed ladder, and not yet verified on Neural2h (the voice actually intended for this dictation).
2. Once a confirmed rate is settled for the full ladder: generate all speeds via `src/audio/gen_dictation_audio.py --transcript drafts/literary_warren_pryce/transcript.json --key literary_warren_pryce --witness-voice <chosen>` (the `--attorney-voice` flag is irrelevant here since no line ever uses that role), then the standard 3-round outlier retry sweep.
3. Splice `transcript.json`/`citations.json`/the resulting durations into `index.html` as `LITERARY_WARREN_PRYCE_TRANSCRIPT`/`_RULE_CITATIONS`/`_DURATIONS`, add a `DICTATIONS` entry with `kind: 'literary'`, a `witnessRoleLabel: 'narrator'`, and live-verify (the `SINGLE_NARRATOR_KINDS` code path this needs was built and regression-tested 2026-10-08, see CLAUDE.md/HANDOFF.md).

## Why this key name
`literary_warren_pryce` — not yet the project's real naming convention (snake_case of the scenario, per CLAUDE.md §3), chosen informally during the trial. Worth confirming/renaming before this ships for real, consistent with how other dictation keys are named after their scenario (e.g. `veltrex_pressure_cooker`, `sidewalk_fall`).
