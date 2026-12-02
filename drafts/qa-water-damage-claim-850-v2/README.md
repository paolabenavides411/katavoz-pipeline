# QA test dictation v2 — homeowner's water-damage claim (burst pipe)

**Status as of 2026-11-03: DRAFT v2 ("Katavoz bot revision"), text + citations only. No audio generated.** This is a revision of `../qa-water-damage-claim-850/` (v1, left untouched). Same story and topic, same two-voice Q&A (af_nova Q / af_sky A test at ~60 and ~200 wpm), no speaker names. Check in with Paola before any audio.

## Files here
Same formats as v1: `transcript.json` (60 lines, `{"line_num","speaker","text"}`, indent 1), `citations.json` (keyed by 0-indexed line, `{tokenIndex, explain, rule, page}`, `tokenIndex` from `TOKEN_RE` in index.html), `story.txt` (one `Q.`/`A.` line per transcript line, matches transcript.json exactly), this README.

## Katavoz bot revision — what changed vs v1 (Paola approved, Nov 3 14:38 PST)
1. **Series commas re-cited.** The first comma of each three-item series (line idx 17 tok 6, 29 tok 5, 33 tok 7) was cited `SEPARATING COMMA.16` (p186), which covers the comma *before the final conjunction*. The first comma has no conjunction after it, so it now cites `SEPARATING COMMA.15` (p186: "Separate items of a series from each other with a comma when there is no coordinate conjunction between the items"). The second comma in each series (before "and") correctly stays `.16`. Line 29's text changed, so its tokens were recomputed (series commas now tok 5 and tok 11, still .15/.16).
2. **Trailing-phrase commas that cited `SEPARATING COMMA.34` (parenthetical like "of course") removed.** No rule in the JSON covers a plain trailing modifying phrase like "almost six weeks after the inspection" or "mostly from worrying". Line 37 was reworded so the comma is a nonessential adjective clause (`SEPARATING COMMA.30`, p195, "Use a comma before a nonessential adjective clause"). Line 49 was reworded into two sentences, so it has no comma there.
3. **"Exhibit 4" capital E** (line idx 20, tok 7): unchanged and still uncited. **Awaiting Paola's style-guide page.** No rule was invented. The "4" stays cited `NUMBER.30`.
4. **"reasonable care" replaced** with **"duty of care"** (bank line 398, LEGAL). Note: "reasonable care" does appear in the bank, but only in the "No dictionary definition found" list (line 479), not as a defined entry.
5. **Answer lengths varied.** Answer word counts (A1..A30): [9, 28, 14, 9, 18, 6, 26, 17, 17, 7, 17, 29, 6, 18, 34, 17, 20, 8, 30, 17, 32, 19, 18, 7, 17, 14, 15, 14, 33, 17]. Short (6-9 words): 7. Medium (14-20): 16. Long (26-34): 7. No lone Yes/No/Well. No answer starts with Yes/No/Well.
6. **All citations rebuilt/verified.** Every punctuation/apostrophe mark is cited (128/128). Every rule ID and page was checked against `katavot-rules-tool/data/style-guide-rules/*.json`. Every `tokenIndex` for edited lines was recomputed with the app's TOKEN_RE. Unchanged lines keep their v1 citations.

### Edited lines (v1 → v2; indices are 0-based)
- **Line idx 1 (A)**
  - v1: This is my first deposition, and I've never been a plaintiff in any lawsuit.
  - v2: This is my first deposition and my first lawsuit.
- **Line idx 3 (A)**
  - v1: On the morning of January 9, I heard an incessant dripping sound inside the kitchen ceiling.
  - v2: On the morning of January 9, I heard an incessant dripping sound in the kitchen ceiling, and I went upstairs to find water spreading across the bathroom floor.
- **Line idx 7 (A)**
  - v1: The pipe ran through an exterior wall of our two-story house, and that wall has little insulation.
  - v2: It was inside an exterior wall with little insulation.
- **Line idx 11 (A)**
  - v1: I can't say for certain. My husband usually handled that, but he was away that week.
  - v2: I honestly can't say for certain.
- **Line idx 13 (A)**
  - v1: That's fair to say, and a more prudent homeowner might have been more vigilant.
  - v2: That's fair to say, and a more prudent homeowner might have been more vigilant. My husband usually handled the faucet, but he was away that week.
- **Line idx 19 (A)**
  - v1: He gave me an invoice for $640, and I submitted it to the insurance company that week.
  - v2: He gave me an invoice for $640.
- **Line idx 23 (A)**
  - v1: I skimmed it, but I'll admit that I didn't read every page meticulously. The language is very dense.
  - v2: I skimmed it, but I'll admit that I didn't read every page meticulously. The language is very dense, and the renewal packet arrived with a stack of other forms.
- **Line idx 25 (A)**
  - v1: I'm aware of that provision now, but our furnace was running the entire night.
  - v2: I'm aware of that provision now.
- **Line idx 29 (A)**
  - v1: We rented two industrial fans, pulled up the wet carpet, and hired a restoration company to dry the walls.
  - v2: We rented two industrial fans, pulled up the wet carpet, and hired a restoration company to dry the walls. The company worked for five days, and it removed the damaged drywall from the kitchen.
- **Line idx 30 (Q)**
  - v1: Your complaint alleges a breach of contract. Is that your understanding of this lawsuit?
  - v2: Your complaint alleges a breach of contract. Is that your understanding as the plaintiff?
- **Line idx 35 (A)**
  - v1: She described the claim as straightforward, and she said the adjustment process usually takes a few weeks.
  - v2: She said the adjustment process usually takes weeks.
- **Line idx 37 (A)**
  - v1: The denial letter arrived in late February, almost six weeks after the inspection. It surprised everyone in my family.
  - v2: The denial letter arrived in late February, which was almost six weeks after the inspection. It surprised everyone in my family, and my husband called the company the same day.
- **Line idx 39 (A)**
  - v1: The letter cited the heating exclusion, and it alleged a lack of reasonable care on our part.
  - v2: The letter cited the heating exclusion, and it alleged that we had breached our duty of care.
- **Line idx 41 (A)**
  - v1: I dispute it adamantly, and I believe the denial is erroneous. The thermostat log shows the house never fell below 66 degrees.
  - v2: I dispute it adamantly, and I believe the denial is erroneous. The thermostat log shows the house never fell below 66 degrees, and our furnace ran the entire night without any failure.
- **Line idx 47 (A)**
  - v1: He used an inhaler for two weeks, and the cough cleared up once we moved out.
  - v2: He used an inhaler for two weeks.
- **Line idx 49 (A)**
  - v1: I've had some insomnia, mostly from worrying about the costs and how uncertain everything still feels.
  - v2: I've had some insomnia lately. I keep worrying about the costs and how uncertain everything still feels.
- **Line idx 57 (A)**
  - v1: I would have wrapped that pipe with insulation, but I still believe the policy should cover this kind of accident.
  - v2: I would have wrapped that pipe with insulation, but I still believe the policy should cover this kind of accident. We believed the heat was enough, and nobody expected the pipe to burst.

## Checks run (2026-11-03)
See the chat report. Summary: words 891; 1,359 alphabetic syllables (overrides, then CMUdict; no fallback used) = 970.7 standard words (syl/1.4); about 1,384 syllables / 988.6 standard words if figures are read aloud. Longest stretch without `, ; : . ?` is 15 words. 0 one-word chunks. 0 single-word comma parentheticals. No `!`. No glitch words (Whittaker, biologist, healthy).

## Rule not found in the JSON (left uncited on purpose)
- Capitalizing **"Exhibit"** in "marked as Exhibit 4" (line idx 20, token 7). Awaiting Paola's style-guide page.

## Vocabulary used (from `src/vocab_bank/harvested_vocabulary.md`, 29 words, bank line numbers)
LEGAL: deposition (296), plaintiff (441), complaint (378), breach of contract (369), allege/alleges/alleged (355), allegation (354), damages (386), exhibit (301), subpoena duces tecum (341), duty of care (398), foreseeable (406), prudent (446), mitigate (428), negotiate (326), mediation (323).
ENGLISH: attorneys (531), incessant (710), nighttime (328), vigilant (933), meticulously (754), accumulated (492), adjustment (498), adamantly (495), erroneous (643), uncertain (913), respiration (852).
MEDICAL: freezing (98), insomnia (125), treatment (200).

## What's NOT done yet
1. Paola's check-in on the text before any audio.
2. Kokoro QA-line testing for af_nova/af_sky on the shortest lines ("It was inside an exterior wall with little insulation.", "I honestly can't say for certain.", "Do you dispute that allegation?").
3. TTS respellings for figures if needed: January 9/8 → "ninth"/"eighth", $640, $18,400, 68, 66, Exhibit 4.
4. Pick a scenario key (CLAUDE.md §3, e.g. `water_damage_claim`) before splicing into `index.html`; `witnessRoleLabel` would be `'plaintiff'`.
