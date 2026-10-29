# literary_snowy_owl_photographer

Recovered 2026-10-28 from a prior "dictation builder" session's scratchpad after that session closed and its replacement reported the content as missing. It was never lost -- the old session's scratchpad directory persisted on disk even after the chat ended, it just wasn't visible to the new session (different session = different scratchpad path) and had never been copied here, which is exactly the failure mode this `drafts/` convention exists to prevent. Moved here now so it survives any future session change.

Dictation #20, "Daniel Marsh, Wildlife Photographer" (snowy owls, male narrator, roster subject #3) -- single-narrator Literary content, voice am_fenrir. First real content built on Kokoro instead of Chirp3 HD (see HANDOFF.md's 2026-10-27 entries for the Kokoro investigation this came out of).

## Files
- `story.txt` -- the source story draft (prose, pre-line-split)
- `transcript.js` -- `LITERARY_SNOWY_OWL_PHOTOGRAPHER_TRANSCRIPT`, 32 lines, speaker "witness" throughout (single narrator)
- `citations.js` -- `LITERARY_SNOWY_OWL_PHOTOGRAPHER_RULE_CITATIONS`, keyed by line index, real style-guide rule IDs
- `owl_data.json` -- per-line supporting data, 32 entries
- `all_durations.json` -- measured durations from a prior generation pass (383 audio files were already confirmed to exist in the `category8-family-law`... no, in the main `dictation_player`/worktree audio output as of this recovery -- verify against the real audio tree before trusting these numbers as current)

## Status as of recovery (2026-10-28)
Not yet spliced into `index.html`. Audio files (384 of them per the session that reported this) already exist on disk from prior generation passes -- cross-check them against `transcript.js`'s actual line text and against whichever lead-in-cut/trailing-silence/soft-point fixes have landed on `main` since those files were generated, since several of those fixes postdate this content's last known-good audio generation. Don't assume the existing audio is still correct without checking it was generated after the relevant fixes.
