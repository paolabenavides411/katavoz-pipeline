# QA test dictation v3 — homeowner's water-damage claim (burst pipe)

**Status as of 2026-11-03: DRAFT v3 ("Katavoz bot revision v3"), text + citations only. No audio generated.** This is a revision of `../qa-water-damage-claim-850-v2/` (v1 and v2 left untouched). Same story and topic, same two-voice Q&A (af_nova Q / af_sky A test at ~60 and ~200 wpm), no speaker names. Check in with Paola before any audio.

## Files here
Same formats as v1: `transcript.json` (60 lines, `{"line_num","speaker","text"}`, indent 1), `citations.json` (keyed by 0-indexed line, `{tokenIndex, explain, rule, page}`, `tokenIndex` from `TOKEN_RE` in index.html), `story.txt` (one `Q.`/`A.` line per transcript line, matches transcript.json exactly), this README.

## Katavoz bot revision v3 — what changed vs v2 (Paola review, Nov 3 14:44 PST)
1. **Answers may start with Yes/No (Paola's override of the earlier rule).** Six answers now do: idx 1, 15, 19, 33 "Yes, ma'am."; idx 23 "No, ma'am."; idx 5 plain "Yes." The attorney (af_nova, a female voice) is addressed as **ma'am** every time. Citations: comma after Yes/No before "ma'am" = `SEPARATING COMMA.32` (p197, direct address; the guide's own CAPITALIZATION.1 example is "Yes, sir. She was wearing bright red."). Idx 15 "Yes, ma'am, it's…" uses a pair of commas around the address, `SETTING-OFF COMMA.15` (p226, the guide's example "Yes, ma'am, we did see her there."). Period after "ma'am" = `PERIOD.4` (p67, a fragment that stands for a complete thought). Period after plain "Yes" before new information = `YES AND NO.6` (p426). Apostrophe in ma'am = `APOSTROPHE.16` (p263, letters left out of "madam"). Note: these create one-word chunks ("Yes,", "ma'am.", "Yes.") on purpose; check the TTS rendering.
2. **Tag questions with the semicolon rule** on idx 18 "; is that correct?", 24 "; correct?", 32 "; is that right?", 42 "; correct?" (idx 12 already had one). `TAG CLAUSE.4` (p387) puts the semicolon before a tag clause containing right, true or correct. `TAG CLAUSE.1` (p383) puts the question mark after it. The short "; correct?" is supported by TAG CLAUSE.4's wording and by the ch27 example `NO PUNCTUATION.1` ("But you have no proof of that; correct?"). The one-word chunk "correct?" is intentional.
3. **Dashes, written as two hyphens with a space on each side (" -- "), the style guide's and existing dictations' convention.** idx 3 "went down to the -- no." (`DASH.7`, p144: dash before and period after "no" after an interruption); idx 9 "left the -- we let…" and idx 43 "for -- I think it was nearly a month" (`DASH.2`, p138: sentence begun and not completed). Each hyphen is its own cited token (first half / second half), as in index.html. The word after a dash is lowercase (DASH.1).
4. **"Exhibit 4" capital E (idx 20, tok 7) still uncited.** Paola's suggested rule is a number rule for a noun before a figure, like "No. 4". The JSON has `NUMBER.32` (p338) and `ABBREVIATION.34` (p251) / `PLURALS.26` (p471) for "No." before a figure, and `NUMBER.31` (p337) whose example shows "This is Exhibit 4 and is on the same topic." None of them states that the noun is capitalized. A read-only Claude check reached the same conclusion. **Still awaiting Paola's exact page.**
5. **Trimmed** to stay within 850 ±50 words (see edited lines). Answer-length mix kept (7 short, 16 medium, 7 long).

### Edited lines (v2 → v3; 0-based)
- **idx 1 (A)**
  - v2: This is my first deposition and my first lawsuit.
  - v3: Yes, ma'am. This is my first deposition.
- **idx 3 (A)**
  - v2: On the morning of January 9, I heard an incessant dripping sound in the kitchen ceiling, and I went upstairs to find water spreading across the bathroom floor.
  - v3: On the morning of January 9, I heard an incessant dripping sound in the kitchen ceiling, and I went down to the -- no. I went upstairs to find water on the bathroom floor.
- **idx 5 (A)**
  - v2: According to the weather service, it fell well below zero during the nighttime hours.
  - v3: Yes. According to the weather service, it fell well below zero during the nighttime hours.
- **idx 8 (Q)**
  - v2: Had you taken any steps to protect that pipe from the cold weather?
  - v3: Had you taken any steps to protect that pipe from the cold?
- **idx 9 (A)**
  - v2: We kept the heat at 68 degrees, and on the coldest nights we left the bathroom faucet dripping.
  - v3: We kept the heat at 68 degrees, and on the coldest nights we left the -- we let the bathroom faucet drip.
- **idx 15 (A)**
  - v2: It's foreseeable in general, but our heat was on, and we had never had a problem before.
  - v3: Yes, ma'am, it's foreseeable in general, but our heat was on, and we had never had a problem before.
- **idx 16 (Q)**
  - v2: What did you do once you realized water was coming through the ceiling?
  - v3: What did you do once you realized water was coming through?
- **idx 18 (Q)**
  - v2: Did the plumber give you a written estimate or an invoice for that visit?
  - v3: The plumber gave you an invoice for that visit; is that correct?
- **idx 19 (A)**
  - v2: He gave me an invoice for $640.
  - v3: Yes, ma'am. He gave me an invoice for $640.
- **idx 23 (A)**
  - v2: I skimmed it, but I'll admit that I didn't read every page meticulously. The language is very dense, and the renewal packet arrived with a stack of other forms.
  - v3: No, ma'am. I skimmed it, but I'll admit that I didn't read every page meticulously. The language is very dense, and the renewal packet arrived with other forms.
- **idx 24 (Q)**
  - v2: Are you aware the policy excludes damage that results from a failure to maintain heat?
  - v3: The policy excludes damage that results from a failure to maintain heat; correct?
- **idx 29 (A)**
  - v2: We rented two industrial fans, pulled up the wet carpet, and hired a restoration company to dry the walls. The company worked for five days, and it removed the damaged drywall from the kitchen.
  - v3: We rented two industrial fans, pulled up the wet carpet, and hired a restoration company to dry the walls. The company worked for five days, and it removed the damaged drywall.
- **idx 31 (A)**
  - v2: That's my understanding, and I believe the company simply didn't honor the promises written into our policy.
  - v3: That's my understanding, and I believe the company didn't honor the promises written into our policy.
- **idx 32 (Q)**
  - v2: Did anyone from the insurance company inspect the house during the repairs?
  - v3: An adjuster from the insurance company inspected the house during the repairs; is that right?
- **idx 33 (A)**
  - v2: An adjuster came on the fourth day, measured the moisture that had accumulated in the walls, and photographed every room.
  - v3: Yes, ma'am. An adjuster came on the fourth day, measured the moisture that had accumulated in the walls, and photographed every room.
- **idx 34 (Q)**
  - v2: What did the adjuster tell you at the end of that inspection?
  - v3: What did the adjuster tell you after that inspection?
- **idx 37 (A)**
  - v2: The denial letter arrived in late February, which was almost six weeks after the inspection. It surprised everyone in my family, and my husband called the company the same day.
  - v3: The denial letter arrived in late February, which was almost six weeks after the inspection. It surprised everyone in my family, and my husband called the company.
- **idx 38 (Q)**
  - v2: What reason did the insurance company give for denying the claim?
  - v3: What reason did the company give for denying the claim?
- **idx 41 (A)**
  - v2: I dispute it adamantly, and I believe the denial is erroneous. The thermostat log shows the house never fell below 66 degrees, and our furnace ran the entire night without any failure.
  - v3: I dispute it adamantly, and I believe the denial is erroneous. The thermostat log shows the house never fell below 66 degrees, and our furnace ran the entire night.
- **idx 42 (Q)**
  - v2: Was any part of your home unusable while the repairs were being done?
  - v3: You had to move out of your home while the repairs were being done; correct?
- **idx 43 (A)**
  - v2: The kitchen and the upstairs bathroom were both unusable, and we stayed with my sister for nearly a month.
  - v3: The kitchen and the upstairs bathroom were both unusable, and we stayed with my sister for -- I think it was nearly a month.
- **idx 57 (A)**
  - v2: I would have wrapped that pipe with insulation, but I still believe the policy should cover this kind of accident. We believed the heat was enough, and nobody expected the pipe to burst.
  - v3: I would have wrapped that pipe with insulation, but I still believe the policy should cover this loss. We believed the heat was enough, and nobody expected the pipe to burst.
- **idx 59 (A)**
  - v2: I appreciate that, and I hope the jury understands how hard these past few months have been.
  - v3: I appreciate that, and I hope the jury understands how hard these months have been.

## Checks (v3)
Words 887 (dashes not counted); answer lengths [7, 33, 15, 9, 21, 6, 26, 19, 17, 9, 17, 28, 6, 18, 31, 16, 22, 8, 27, 17, 29, 23, 18, 7, 17, 14, 15, 14, 31, 15]. 880 alphabetic words, 1,337 syllables = 955.0 standard words (about 1,362 syllables / 972.9 if figures are read aloud). 155/155 marks cited, 0 invented rules or pages, longest unbroken stretch 14 words (15 counting a "--" token). No `!`, no em-dash character.

## Rule not found in the JSON (left uncited on purpose)
- Capitalizing **"Exhibit"** in "marked as Exhibit 4" (line idx 20, token 7). Awaiting Paola's style-guide page.

## Vocabulary used (29 words, unchanged from v2)
(from `src/vocab_bank/harvested_vocabulary.md`, 29 words, bank line numbers)
LEGAL: deposition (296), plaintiff (441), complaint (378), breach of contract (369), allege/alleges/alleged (355), allegation (354), damages (386), exhibit (301), subpoena duces tecum (341), duty of care (398), foreseeable (406), prudent (446), mitigate (428), negotiate (326), mediation (323).
ENGLISH: attorneys (531), incessant (710), nighttime (328), vigilant (933), meticulously (754), accumulated (492), adjustment (498), adamantly (495), erroneous (643), uncertain (913), respiration (852).
MEDICAL: freezing (98), insomnia (125), treatment (200).

## What's NOT done yet
1. Paola's check-in on the text before any audio.
2. Kokoro QA-line testing for af_nova/af_sky on the short lines and the one-word chunks ("Yes,", "ma'am.", "correct?", "-- no.").
3. TTS respellings for figures if needed: January 9/8 → "ninth"/"eighth", $640, $18,400, 68, 66, Exhibit 4.
4. Pick a scenario key (CLAUDE.md §3, e.g. `water_damage_claim`) before splicing into `index.html`; `witnessRoleLabel` would be `'plaintiff'`.
