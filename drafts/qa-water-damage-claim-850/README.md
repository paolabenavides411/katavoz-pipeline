# QA test dictation — homeowner's water-damage claim (burst pipe)

**Status as of 2026-11-03: DRAFT, text + citations only. No audio generated.** Built from plan `you-are-planning-not-fuzzy-cat.md`: an ~850-word, two-voice Q&A deposition meant for testing the calibrated Kokoro voices **af_nova (Q / attorney)** and **af_sky (A / witness)** at ~60 and ~200 wpm. It's QA, not narration, because CLAUDE.md §6/§8 says narration calibration doesn't carry over to QA. Check in with the user before any audio.

## Files here
- `transcript.json`: 60 lines (30 Q/A pairs) in the shape `{"line_num", "speaker": "attorney"|"witness", "text"}`. Lines alternate attorney/witness. No speaker names, since nobody is addressed by name.
- `citations.json`: per-mark rule citations keyed by 0-indexed line, in the same shape as `*_RULE_CITATIONS` in `index.html`. `tokenIndex` is the token's position in `tokenize(text)` (`TOKEN_RE` from index.html). Apostrophes are cited on the word token that contains them, and month and figure formatting are cited on the word/number token.
- `story.txt`: the same content, one `Q.`/`A.` line per transcript line. This is the format `artifacts/vocab-check-2026-11-03/count_passage.py` reads. The two-spaces-after-period display convention is NOT applied; that happens at splice time.

## Checks run (2026-11-03)
- **Words:** 865 (avg 14.4 per line). Answers run 14–22 words and questions 5–15.
- **Syllables:** 1,320 alphabetic syllables (the count_passage.py method: overrides first, then CMUdict; digits aren't counted), which gives **942.9 standard words** (syl/1.4). If the figures are read aloud ("January ninth", "six hundred forty dollars", "eighteen thousand four hundred dollars", etc.), that adds about 26 syllables, for roughly 1,346 syllables / **~961 standard words**, or about 16.0 min at 60 wpm and 4.8 min at 200 wpm. No words fell through to the estimate fallback. Note: `pronouncing`/`syllables` aren't installed system-wide, so the CMUdict data was read directly, read-only, from `artifacts/pacing-prototype-2026-11-02/pylibs/cmudict/data/cmudict.dict`, using the same logic as count_passage.py. Nothing in that folder was modified or imported.
- **Break spacing:** the longest stretch without an internal `, ; : . ?` is 15 words. Zero lines have a 16+ word stretch.
- **Chunks:** a `split_into_natural_chunks`-style split (break after any word ending in `, ; : . ! ?`) gives **zero 1-word chunks**. No single word is wrapped in commas. No answer starts with a lone "Yes"/"No"/"Well".
- **Citations:** 138/138 marks cited (128 punctuation/apostrophe tokens + 10 month/figure tokens). Every `rule` id and `page` matches `katavot-rules-tool/data/style-guide-rules/*.json` exactly, with 0 invented IDs. This was re-verified independently against the saved file.
- No `!` (reporting-conventions: NO EXCLAMATION MARK). No glitch words (Whittaker, biologist, healthy) and no non-English names.

## Rule not found in the JSON (left uncited on purpose)
- Capitalizing **"Exhibit"** in "marked as Exhibit 4" (line index 20, token 7). No rule in ch19 or anywhere else in the JSON covers it, so it has no citation. Paola to supply the chapter/page. The "4" itself is cited as NUMBER.30.

## Vocabulary used (from `src/vocab_bank/harvested_vocabulary.md`)
LEGAL: deposition, plaintiff, complaint, breach of contract, allege(s/d), allegation, damages, exhibit, subpoena duces tecum, reasonable care, foreseeable, prudent, mitigate, negotiate, mediation.
ENGLISH: attorneys, incessant, nighttime, vigilant, meticulously, accumulate(d), adjustment, adamantly, erroneous, uncertain, respiration.
MEDICAL: freezing, insomnia, treatment.

## What's NOT done yet
1. User check-in on the text before any audio.
2. Kokoro QA-line testing for af_nova/af_sky on short lines (per CLAUDE.md §6, narration `CALIBRATED_RATES` can't be assumed to carry over). The shortest lines are "Do you dispute that allegation?" (5 words) and "Where exactly was the pipe that failed?" (7 words).
3. TTS respellings for figures if needed: January 9/8 → "ninth"/"eighth", $640, $18,400, 68, 66, Exhibit 4.
4. Pick a scenario key per CLAUDE.md §3 (snake_case, e.g. `water_damage_claim`) before splicing into `index.html`. `witnessRoleLabel` would be `'plaintiff'`.
