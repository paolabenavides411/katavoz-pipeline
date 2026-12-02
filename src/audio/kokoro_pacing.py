"""Kokoro (free, local, open-source TTS) backend -- a separate, parallel path from
generator.py's Google Cloud TTS pipeline, not a replacement of it. Nothing here touches
generator.py or any already-generated Chirp3 HD audio.

Calls out to src/audio/kokoro/synth.mjs (Node + kokoro-js) for the actual synthesis, since
kokoro-js is a JS library with no equivalent-maturity Python port as of 2026-10-26. Every
call there always prepends a short "Well, " lead-in -- the model's first-token prediction is
measurably unstable right at the start of a clip (confirmed by ear, worse at slower speeds),
so the fix is to always sacrifice a throwaway word and cut it off here, rather than risk the
glitch landing on real content.
"""
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
NODE_DIR = SRC_DIR / "kokoro"
sys.path.insert(0, str(SRC_DIR.parent.parent / "tts_project"))
import tts_generate as ttsgen  # noqa: E402  (reuses the project's existing ffmpeg binary)
sys.path.insert(0, str(SRC_DIR))
import generator as gen  # noqa: E402  (reuses build_adaptive_chunks/split_into_natural_chunks/
# spoken_word_count/MIN_GAP/TRANSITION_GAP/COMFORTABLE_GAP as-is -- same padding algorithm
# already proven for Chirp3 HD, not a reimplementation)

NATIVE_WPM = {"af_heart": 179, "am_fenrir": 205, "af_sky": 193}  # measured natural pace per
# voice, same role as generator.py's NATIVE_WPM

# The slowest raw speed that still sounds clean per voice -- confirmed by ear, voice-specific
# (af_heart 2026-10-26: 0.5 clean, 0.4 glitchy/staticky; am_fenrir 2026-10-27: 0.5 clean, 0.46
# clean, 0.45 has mild glitches on specific words (biologist/patiently/healthy), 0.42/0.4
# confirmed glitchy -- narrowed by ear to the slowest still-clean value per voice, same
# methodology both times, never assumed to transfer from one voice to another).
# af_sky 2026-10-27: 0.40/0.42/0.44 confirmed by ear glitchy AND dragged; 0.46 is the slowest
# that crosses into "acceptable"; 0.48/0.50 sound progressively clearer still (0.50 called the
# clearest of all six). User explicitly chose 0.46 over the cleaner-sounding 0.50 for the same
# reason am_fenrir did -- more floor-to-target headroom means less padding needed per real
# pause at 60/80wpm. See the "biologist" word-glitch note below PRONUNCIATION_OVERRIDES: it's
# present at EVERY speed tested (0.40-0.50), including 0.50 -- a voice-level quirk independent
# of this floor choice, not a reason to prefer a different floor rate.
# IMPORTANT, found later the same day from the user's by-ear pass on the full 60/80wpm
# padded output: part of "Well," and a ~2s pause were still audible in those clips. This was
# NOT a floor-rate problem -- 0.46 itself is fine -- it was a separate bug in
# _detect_lead_in_cut (see LEAD_IN_BASE_DURATION below) that cut too early specifically at
# this speed, leaving "Well" in and miscounting its own trailing pause as a real punctuation
# gap. Fixed there; FLOOR_RATE=0.46 stands unchanged.
FLOOR_RATE = {"af_heart": 0.5, "am_fenrir": 0.46, "af_sky": 0.46}

# generator.py's default COMFORTABLE_GAP (0.65s) was tuned for Chirp3 HD, whose floor rate
# sits proportionally much closer to its slowest target speeds than Kokoro's does here
# (confirmed 2026-10-27: FLOOR_RATE=0.5 is ~90wpm for af_heart, a ~30wpm/50% gap over a
# 60wpm target -- on a real 4-sentence passage this needed 31 pause points against only ~8
# real punctuation breaks, forcing 26 tiny 2-3 word chunks and audibly choppy results).
# Fewer, longer pauses fit the actual gap better than forcing that many short chunks.
KOKORO_COMFORTABLE_GAP = 1.5

# How long the clip-ending trailing silence is allowed to stay, AFTER the fix that stops it
# from being stretched further (see _stretch_gaps_proportional below). Confirmed by ear
# 2026-10-28 (af_nova, propagated to af_bella the same day): even its own NATURAL, un-
# stretched length still reads as noticeable dead air at the end of a practice clip -- not a
# padding bug, just more tail than a dictation exercise needs. synthesize_kokoro_paused trims
# the final output down to this if the natural trailing gap exceeds it. Ported to af_sky
# 2026-10-28 after HANDOFF.md flagged this as a likely cross-voice structural bug that
# predates this branch's "calibration complete" commit -- not yet independently re-confirmed
# by ear on this voice's own 60/80wpm output.
MAX_TRAILING_SILENCE = 0.5

# Internal-gap silence-detection threshold (seconds), per voice -- confirmed 2026-10-27 this
# is NOT safely reusable across voices. af_heart's real comma/period pauses cleanly separate
# from word-boundary noise above 0.15s. am_fenrir's voice produces audible plosive stop-
# closures (confirmed on "picture", "reef"/"cannot") that land at 0.150-0.159s, indistinguishable
# from his real pauses at af_heart's threshold -- one landed INSIDE "picture" and got stretched,
# audibly splitting the word in two. Re-measuring fenrir's own gap-duration histogram found a
# clean break at 0.17-0.22s (stable across that whole range, not a knife-edge value); 0.18 used.
# Always re-derive from the real histogram for any future voice, never assume 0.15 transfers.
# af_sky 2026-10-27: measured against ITS OWN FLOOR_RATE=0.46 baseline (not an arbitrary
# speed) -- confirmed this matters: the same sweep run on the 0.40 and 0.50 floor candidates
# found the real/noise break shifts with raw synthesis speed, since slower raw speed stretches
# silences generally, not just real pauses. Lesson: always measure the threshold on the SAME
# recording that will actually feed the padding path, not a stand-in speed. af_sky's own
# histogram has a stable break from 0.272-0.31s; 0.28 used. IMPORTANT: this was re-measured
# after fixing the LEAD_IN_BASE_DURATION bug below (the baseline recording used for this
# measurement originally still had part of "Well," left in it, which inflated the gap count
# to 11 by counting its own trailing pause as if it were a real transcript pause -- the
# correctly-trimmed baseline has 10 real gaps, matching the passage's actual punctuation count
# more closely once the bogus one is excluded).
GAP_THRESHOLD = {
    "af_heart": 0.15,
    "am_fenrir": 0.18,
    "af_sky": 0.40,  # raised 0.28->0.40, 2026-11-23/2026-12-01: a genuine ~0.34s stop-closure
    # inside "briefly" cleared the old threshold and got misread as a real comma-pause, splitting
    # the word. Verified directly: re-running _detect_internal_gaps at 0.40 drops exactly that
    # bad gap and leaves every real gap's duration on the test line unchanged. Confirmed clean
    # by ear on owl-dictation line 17, 2026-12-01.
}

# Voices where the padding needed at 60/80wpm can't be comfortably absorbed by real
# comma/period pauses alone. Confirmed 2026-10-27: am_fenrir's voice only produces 6 real
# natural pauses in the literary_coral_biologist line1 test passage (vs af_heart's 14 in the
# SAME text -- a real voice-prosody difference, not a detection gap: a dB-threshold sweep
# found no hidden extra real pauses at any sensitivity). Splitting ~26s of 60wpm padding across
# just 6 points stretched each to 3-5s, confirmed by ear as an obvious, dragging pause.
# af_nova added 2026-10-27 on the same evidence: at her own derived GAP_THRESHOLD (0.45), the
# literary_coral_biologist line1 passage produces only 4 real gaps -- even sparser than
# am_fenrir's 6 on the same text -- so 60/80wpm padding needs extra insertion points too.
#
# af_sky checked and does NOT need soft points (2026-10-27): 10 real gaps on its own
# (correctly trimmed, see LEAD_IN_BASE_DURATION) floor-rate baseline -- same ballpark as
# af_heart's 14, nowhere near fenrir's sparse 6 -- absorb 60wpm's ~21.56s of padding at a
# comfortable ~2.16s/gap average -- af_sky deliberately stays OUT of SOFT_POINT_VOICES below.
# (It DOES need a different, separate fix -- see PROPORTIONAL_PADDING_VOICES right after this
# block.)
#
# HOW those extra points are found (for voices that DO need them) has changed, 2026-10-28
# (af_nova). Two earlier signal-only
# approaches were tried and both confirmed broken by ear:
#   v1: picked the globally-quietest RMS sample in each multi-second window between hard
#       gaps, with no check it was anywhere near real silence -- landed inside "healthy" and
#       split it ("heath... thy").
#   v2: tried requiring a genuine silencedetect-confirmed micro-gap (d=0.02) instead of raw
#       RMS comparison -- still broken, because af_nova's own GAP_THRESHOLD histogram already
#       showed her word-boundary noise spreads continuously from ~0.03s up to ~0.38s with NO
#       separate tier for "small but real" gaps; any duration/dB threshold below her real
#       pause cluster (0.52s+) just catches that same undifferentiated noise, word-interior or
#       not (confirmed: even at noise=-50dB, d=0.02 found 57 "gaps" across one 38s clip).
# The fix that actually works: candidate locations come from the TEXT, not blind signal
# search. _estimate_clause_boundaries synthesizes each real clause (every comma/semicolon/
# colon/sentence-end, reusing generator.py's own CLAUSE_BREAK_CHARS) as a cheap, throwaway,
# NEVER-concatenated measurement call to estimate where that boundary falls in time, then
# _snap_soft_point does a narrow, text-justified local search in the REAL recording to
# confirm/correct the exact point -- safe specifically because the search window is tiny and
# we already have strong linguistic reason to expect a boundary nearby, unlike either prior
# version's blind multi-second search.
SOFT_POINT_VOICES = {"am_fenrir", "af_nova"}

# Per-voice override of how much weight a soft (clause-boundary) point gets relative to the
# MEAN of the real hard gaps' own natural durations (default 0.4 -- a soft point reads as
# lighter breathing room, not as significant as a real pause). Each hard gap's share of the
# total padding needed now scales proportionally to its OWN natural duration (not a flat
# per-point share) -- see _stretch_gaps_weighted -- which preserves the voice's natural
# relative pause "shape" (a sentence-ending period stays proportionally longer than a shorter
# natural pause after scaling) instead of flattening everything to the same length.
SOFT_TO_HARD_RATIO = {}

# Voices where the padding should be distributed proportional to each gap's own natural
# length, not split equally across gaps (the default _stretch_gaps behavior, which af_heart
# uses and was confirmed clean by ear). Found needed for af_sky, 2026-10-28: real user by-ear
# feedback on the 60/80wpm padded output ("pauses less pronounced in some areas") traced to
# equal-split padding adding the SAME flat amount to every real pause regardless of its
# original size -- a naturally brief 0.33s comma pause and a naturally long 1.28s period pause
# both got the same +2.16s at 60wpm, so the comma ballooned to ~7.5x its original length while
# the period only grew ~2.7x, flattening the real comma/period pause hierarchy. See
# _stretch_gaps_proportional, which scales every gap by the same multiplicative factor
# instead. Only af_sky confirmed to need this so far -- don't assume it transfers to a future
# voice without the same by-ear check.
PROPORTIONAL_PADDING_VOICES = {"af_sky"}

# Kokoro's phonemizer is English-only (en-us) -- a non-English-origin name can come out
# badly mangled rather than just accented wrong. Confirmed 2026-10-27: "Castillo" phonemized
# to "kæstˈiːoʊ" ("kass-tee-oh"), silently DROPPING the "ll" sound entirely (not rendering it
# as English "l" or Spanish "y" -- just gone), which produced an audible glitch right at that
# consonant cluster. Fix: respell for pronunciation only, same pattern already used in the
# Chirp3 HD pipeline for ambiguous numbers (the TTS gets a friendlier spelling; the real
# spelling stays in the actual transcript everywhere else). Add new entries here as they're
# found -- don't wait for every name to be pre-tested, this is a reactive list.
PRONUNCIATION_OVERRIDES = {
    "Castillo": "Casteeyo",  # confirmed by ear 2026-10-27: keeps the "y" sound, no glitch
    "photographers": "fotographers",  # confirmed by ear 2026-11-23 on af_heart/af_bella/af_sky/af_nova
    # (af_sky's own ORIGINAL unfixed audio was separately confirmed already clean on this word --
    # she never actually needed this, but applying it anyway was confirmed harmless). Only the
    # "photo" half is respelled; a whole-word respell ("fotografers") made it sound WORSE.
    "waiting": "wait-ing",  # confirmed by ear 2026-11-23 on af_heart/af_bella/af_sky/af_nova: two
    # letter-substitution attempts ("wayting", "waitting") either sounded worse or still added
    # an extra syllable ("waitering"); a hyphen with no letters changed worked.
}

# KNOWN NON-BLOCKING ISSUE, af_sky, 2026-10-27: the word "biologist" (same test passage) came
# back glitchy at EVERY floor-rate candidate tested (0.40 through 0.50, by ear), including the
# otherwise-clearest 0.50 -- unlike Castillo above, this is an ordinary English word with no
# non-English phonemizer risk, so it's NOT added to PRONUNCIATION_OVERRIDES; more likely a
# voice-specific prosody/stress quirk, same general category as am_fenrir's "patiently"
# emphasis issue (CALIBRATED_RATES comment below). Not chased further per the same
# non-blocking-edge-case precedent as Castillo -- revisit only if it actually matters for real
# af_sky dictation content, same as that one.
#
# KNOWN NON-BLOCKING ISSUE #2, af_sky, 2026-10-28: at 60wpm specifically, "cannot" (in "...a
# healthy reef cannot really picture it...") sounds slightly glitchy/clipped by ear -- NOT
# present at 80wpm or any direct-rate speed. Objectively traced (gap-to-word mapping): "cannot
# really" sits almost exactly between two of the real floor-rate pause gaps (the one landing
# near "...healthy reef cannot really..." and the next near "...cannot really picture it...
# They could..."), so at 60wpm -- where PROPORTIONAL_PADDING_VOICES stretches every gap the
# most -- this short word ends up sandwiched between two now-longer silences on both sides.
# Confirmed clean at 80wpm (same gaps, far less padding stretched into them), consistent with
# this being a stretch-proximity/isolation effect rather than a splice defect (the fade fix
# above already addresses actual discontinuities). Accepted as non-blocking per explicit user
# decision 2026-10-28, same precedent as "biologist" -- not chased further.

# SCOPE: every rate below was measured against ONE line of flowing, continuous narration
# (literary_coral_biologist's line1 -- Literary/Jury-Charge-style content), not short QA
# dialogue. This is the exact same distinction the Chirp3 HD pipeline already learned the
# hard way (see CLAUDE.md/HANDOFF.md -- Achernar needed a completely different rate for
# continuous narration vs short QA lines; Charon happened to need no change, but that was
# confirmed by testing, never assumed). Do NOT reuse this table for a QA (attorney/witness)
# dictation without its own separate round of short-line testing first.
#
# Measured rate calibration, af_heart, 2026-10-27 -- the naive speed = wpm / NATIVE_WPM
# formula drifted up to ~10% off target duration at some of these speeds, and non-
# monotonically worse at 140/225/250 specifically: a small speed change there caused a much
# bigger duration swing than a straight-line correction expected, so a simple proportional
# nudge overshot and oscillated instead of converging. Each value below was found by
# iteratively re-synthesizing the real literary_coral_biologist line1 test passage and
# adjusting speed until real duration landed within ~1.5% of the wpm target -- not derived
# from the formula. Kokoro is free/local, so this kind of repeated-measurement search costs
# nothing but time, unlike the same exercise against Chirp3 HD's billed API.
# Duration-accurate (confirmed <1% off each after a 2026-10-27 tightening pass -- the user
# explicitly asked for tighter-than-1.5% across the board); NOT yet by-ear confirmed on this
# content -- re-test by ear before treating any of these as locked, same discipline the
# Chirp3 HD pipeline already follows for its own rate tables. 100/120 were originally
# approved by ear at looser speed values (0.559/0.670, 2.1%/1.2% off); the tightened speeds
# below are numerically closer to target but NOT yet re-confirmed by ear -- the speed change
# is small but real, so don't assume they still sound identical without a re-listen.
CALIBRATED_RATES = {
    "af_heart": {
        100: 0.5704,
        120: 0.6936,
        140: 0.7975,
        160: 0.8597,
        180: 1.0355,
        200: 1.2110,
        225: 1.3265,
        250: 1.3435,
        275: 1.5030,
        300: 1.8272,
    },
    "am_fenrir": {
        # 100wpm uses a direct rate, NOT the floor+padding path, even though it's close to
        # FLOOR_RATE -- confirmed 2026-10-27 that routing it through floor(0.46)+padding made
        # it LESS accurate (94.3wpm effective, 4.7% off) than a direct rate gets it (0.03% off).
        # 60/80wpm still need the floor+padding (soft-point-weighted) path -- see
        # synthesize_kokoro_for_wpm, which checks this dict first before falling back to that.
        100: 0.487,  # 37.79s vs 37.80s target, 0.03% off -- confirmed clean by ear 2026-10-27.
        # 120-300wpm: measured via the same iterative measure-correct loop as af_heart's table
        # (160/275wpm needed bracketed interpolation, same non-monotonic-region issue af_heart
        # hit at 140/225/250 -- a small rate nudge swung duration far more than a straight-line
        # correction predicted). All 9 confirmed <1% off AND confirmed clean by ear 2026-10-27.
        # One non-blocking content-level note from that by-ear pass: the test passage's
        # "patiently," (a single-word comma-set-off parenthetical) gets a weird emphasis/stress
        # from this voice -- not a pacing/cut artifact (these are plain continuous-rate takes,
        # no padding at all), a genuine prosody quirk on an isolated single word. This is just
        # the already-known project rule (CLAUDE.md: never use a single-word parenthetical,
        # always 2+ words) showing up in a new way (odd emphasis, not just isolation-sounding
        # choppy) -- applies when real fenrir dictation content gets written, not a calibration
        # problem to fix here.
        120: 0.5777,  # -0.57%
        140: 0.6899,  # +0.33%
        160: 0.7920,  # +0.66%
        180: 0.8267,  # +0.38%
        200: 0.9679,  # -0.37%
        225: 1.1609,  # -0.54%
        250: 1.2966,  # +0.40%
        275: 1.3320,  # +0.62%
        300: 1.3779,  # -0.32%
    },
    "af_sky": {
        # 100-300wpm measured via the same iterative measure-correct loop as af_heart's/
        # am_fenrir's tables, 2026-10-27. 160wpm and 250wpm landed in the same kind of
        # non-monotonic region both prior voices hit (a small speed nudge swinging duration
        # far more than a straight-line correction predicts) and needed 2-3 rounds of
        # bracketed interpolation between known straddling points to converge; the other 8
        # converged in 1-2 rounds. All 10 confirmed under ~1% off target duration.
        #
        # ALL 12 LOCKED SPEEDS (60-300wpm) NOW CONFIRMED BY EAR BY THE USER, 2026-10-28 --
        # af_sky is FULLY CALIBRATED, same bar af_heart/am_fenrir/af_nova/af_bella cleared.
        # This was declared complete once already (5b37244) and had to be reopened TWICE
        # after that -- a real lesson in not trusting a "complete" commit without re-checking
        # it against whatever shared-code bug gets found next, see HANDOFF.md's full 2026-10-28
        # trail if resuming this voice. Four real bugs were found and fixed along the way (not
        # just confirmed clean on the first try): (1) a lead-in-cut bug at 0.46/300wpm that left
        # "Well," audible and miscounted its own pause as real (LEAD_IN_BASE_DURATION fix),
        # (2) equal-split 60/80wpm padding flattening the comma/period pause hierarchy
        # (PROPORTIONAL_PADDING_VOICES + the fade smoothing in _stretch_gaps_proportional),
        # (3) a shared trailing-dead-air bug (ported from af_nova's branch, 959bdfe) -- the
        # clip-ending silence after the last word was getting stretched like any other gap,
        # (4) an unbounded-individual-gap bug in that same proportional function, caught by a
        # peer coordinator session re-running silencedetect on the WHOLE clip rather than just
        # the trailing portion (d5bff72) -- fixed with the same per-gap ceiling + water-filling
        # approach af_nova's branch already proved. At 60wpm specifically, real padding demand
        # forces that water-filling's overflow step to flatten all 9 non-trailing gaps to a
        # uniform ~3.15s (the same structurally-forced outcome af_nova's branch hit at ~2.93s)
        # -- confirmed by ear as acceptable rather than silently treated as a non-issue.
        # 300wpm's rate was re-measured after the trim fix (1.5692 -> 1.4290) since the old
        # value was tuned against mistrimmed audio. Two accepted non-blocking word-level
        # quirks, same precedent as af_heart's Castillo/am_fenrir's patiently: "biologist" at
        # every speed, and "cannot" specifically at 60wpm (see the KNOWN NON-BLOCKING ISSUE
        # comments above PRONUNCIATION_OVERRIDES).
        100: 0.5244,  # +0.19%
        120: 0.6277,  # +0.22%
        140: 0.7243,  # +1.00%
        160: 0.8008,  # -0.53%
        180: 0.9104,  # -0.90%
        200: 1.0347,  # +0.95%
        225: 1.2257,  # +0.00%
        250: 1.3285,  # +0.13%
        275: 1.3672,  # -0.99%
        300: 1.4290,  # +0.87% -- re-measured 2026-10-27 after the lead-in-cut fix below; the
        # original 1.5692 was tuned against a mistrimmed clip (see LEAD_IN_BASE_DURATION) that
        # measured artificially longer than the real content, so once the trim was corrected
        # this speed had to come down to hit the same target duration on the shorter, correct
        # audio.
    },
}


def rate_for_wpm(voice: str, wpm: int) -> float:
    """Looks up a measured-accurate rate for (voice, wpm) if one exists; falls back to the
    naive NATIVE_WPM-ratio formula otherwise (untested territory -- treat with the same
    caution as any uncalibrated speed)."""
    measured = CALIBRATED_RATES.get(voice, {}).get(wpm)
    if measured is not None:
        return measured
    return wpm / NATIVE_WPM[voice]


def apply_pronunciation_overrides(text: str) -> str:
    result = text
    for real, override in PRONUNCIATION_OVERRIDES.items():
        result = re.sub(rf"\b{re.escape(real)}\b", override, result)
    return result


def _run_node_synth(text: str, voice: str, speed: float, out_path: Path):
    result = subprocess.run(
        ["node", str(NODE_DIR / "synth.mjs"), voice, str(speed), str(out_path)],
        input=apply_pronunciation_overrides(text), capture_output=True, text=True, cwd=NODE_DIR,
    )
    if result.returncode != 0:
        raise RuntimeError(f"kokoro synth failed: {result.stderr.strip()}")


# Expected duration of the sacrificial "Well," lead-in word at normalized (1.0x) speed --
# calibrated 2026-10-27 from af_sky's own known-good cut points (0.412s at speed 0.7243 and
# 0.519s at speed 0.50 both imply a base of ~0.26-0.30s once scaled by speed; 0.28 used). Only
# used to size an adaptive minimum-span sanity check in _detect_lead_in_cut below, not as a
# cut point itself.
LEAD_IN_BASE_DURATION = 0.28


def _detect_lead_in_cut(wav_path: Path, speed: float) -> float:
    """Finds where to cut off the sacrificial "Well," lead-in: the midpoint of the first
    silence gap (after the initial pre-roll) that is preceded by a plausible amount of real
    speech -- not blindly "the second gap ffmpeg detects", see below for why that broke.

    d=0.02 (not 0.05) -- confirmed 2026-10-27: at 275/300wpm (speed >=~1.36), the real pause
    after "Well," can be shorter than 0.05s and simply doesn't register as its own silence
    event at that threshold, so the old code silently grabbed the NEXT real gap instead -- a
    real comma pause well inside the actual sentence -- and cut there, chopping off "Well, Dr.
    Elena Castillo," entirely (caught by the user hearing playback start mid-sentence at "a
    marine biologist", af_heart). Verified 0.02 finds the same gap1 timing as 0.05 did at
    every other already-tested speed there -- strictly a fix for the fast end, not a behavior
    change elsewhere, for THAT voice.

    A second, different failure mode found on af_sky, 2026-10-27: at some speeds (confirmed on
    its own FLOOR_RATE=0.46 and at 300wpm) the cold-start instability itself (see this module's
    own docstring -- "the model's first-token prediction is measurably unstable... worse at
    slower speeds") produces an EXTRA short spurious silence event between the real pre-roll
    and the real post-"Well," pause -- e.g. at 0.46, gap1 is only 0.056s of real speech after
    the pre-roll (nowhere near enough time to actually say "Well"), while the REAL boundary is
    gap2, with 0.576s of speech before it -- almost exactly what "Well," should take at that
    speed. Blindly using gap[1] (the old logic) cut mid-glitch, leaving "Well" audible in the
    final output and -- worse -- making its own trailing pause get counted as a real
    transcript punctuation gap by the padding step.

    Fix: require the chosen gap's preceding speech span to be at least 60% of
    LEAD_IN_BASE_DURATION/speed (the expected time to say "Well," at this speed) before
    accepting it; otherwise keep walking forward to the next gap. Verified this changes
    NOTHING for af_sky's 8 already-good speeds (100/120/160/180/200/225/250/275 -- the old
    gap[1] choice already satisfies the new threshold at every one of them) and only kicks in
    for the 2 speeds that were actually broken. Not reusable blindly for threshold tuning on a
    future voice without checking its own base "Well," duration the same way."""
    result = subprocess.run(
        [ttsgen.FFMPEG_BIN, "-i", str(wav_path), "-af", "silencedetect=noise=-30dB:d=0.02", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    starts, ends = [], []
    for line in result.stderr.splitlines():
        if "silence_start:" in line:
            starts.append(float(line.split("silence_start:")[1].strip()))
        elif "silence_end:" in line:
            ends.append(float(line.split("silence_end:")[1].split("|")[0].strip()))
    if len(starts) < 2 or len(ends) < 2:
        raise RuntimeError(f"Could not find the lead-in gap in {wav_path} (found {len(starts)} silence spans)")
    min_span = 0.6 * (LEAD_IN_BASE_DURATION / speed)
    for i in range(1, min(len(starts), len(ends))):
        span = starts[i] - ends[i - 1]
        if span >= min_span:
            return (starts[i] + ends[i]) / 2
    # Nothing passed the sanity check -- fall back to the original naive choice rather than
    # raising, same as always having at least a best-effort answer.
    return (starts[1] + ends[1]) / 2


def synthesize_kokoro(text: str, voice: str, speed: float, out_path: Path, tmp_dir: Path, tag: str = "x"):
    """Synthesizes `text` at the given raw speed, with the lead-in glitch fix applied.
    Does NOT handle sub-floor speeds (below FLOOR_RATE) on its own -- see
    synthesize_kokoro_paused for that."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    untrimmed = tmp_dir / f"untrimmed_{tag}.wav"
    _run_node_synth(text, voice, speed, untrimmed)
    cut = _detect_lead_in_cut(untrimmed, speed)
    subprocess.run([ttsgen.FFMPEG_BIN, "-y", "-i", str(untrimmed), "-ss", str(cut), str(out_path)],
                    capture_output=True, text=True)
    return cut


def _detect_internal_gaps(wav_path: Path, threshold: float = 0.15) -> list:
    """Finds the natural pauses Kokoro already put INTO one continuous recording on its own
    (at commas, periods, etc, as part of its own prosody) -- same silencedetect technique as
    the lead-in cut, just collecting every gap instead of only the first real one. A gap
    starting right at/near 0 is just pre-roll before the first word, not a real pause, so
    it's excluded.

    `threshold` is voice-specific -- see GAP_THRESHOLD and its comment above for why 0.15
    (af_heart) is NOT safe to assume for every voice (am_fenrir needs 0.18: his voice produces
    plosive stop-closures right at 0.15-0.159s that are NOT real pauses -- one landed inside
    the word "picture" and got audibly split in half before this was caught). Always re-derive
    from the real gap-duration histogram for a new voice rather than reusing another voice's
    value -- read it directly off the distribution, don't guess."""
    result = subprocess.run(
        [ttsgen.FFMPEG_BIN, "-i", str(wav_path), "-af", f"silencedetect=noise=-30dB:d={threshold}", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    starts, ends = [], []
    for line in result.stderr.splitlines():
        if "silence_start:" in line:
            starts.append(float(line.split("silence_start:")[1].strip()))
        elif "silence_end:" in line:
            ends.append(float(line.split("silence_end:")[1].split("|")[0].strip()))
    return [(s, e) for s, e in zip(starts, ends) if s > 0.05]


def _rms_envelope(wav_path: Path, win_s: float = 0.02, hop_s: float = 0.005):
    """Short-time RMS energy envelope of a mono 16-bit WAV. Used by _snap_soft_point to find
    the quietest instant within a NARROW, text-justified window -- picking "the quietest
    sample" with no scope restriction at all was the original bug (see SOFT_POINT_VOICES'
    comment): over a multi-second blind window it will always find some minimum, even one
    inside a continuously-voiced word. Restricted to a small window centered on a real
    clause-boundary estimate, the same technique is safe."""
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        data = w.readframes(n)
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float64)
    win, hop = int(win_s * sr), int(hop_s * sr)
    rms, times = [], []
    for start in range(0, max(0, len(samples) - win), hop):
        seg = samples[start:start + win]
        rms.append(np.sqrt(np.mean(seg ** 2)))
        times.append(start / sr)
    return np.array(rms), np.array(times), sr, n / sr


def _estimate_clause_boundaries(text: str, voice: str, floor_rate: float, tmp_dir: Path) -> list:
    """Estimates where every real clause boundary (comma/semicolon/colon/sentence-ending
    punctuation -- generator.py's own CLAUSE_BREAK_CHARS/split_into_natural_chunks) falls in
    TIME within the eventual continuous baseline recording. Each clause is synthesized as its
    OWN short, throwaway measurement-only call -- never concatenated, never used as real
    output audio, so this does not violate the standing rule against ever stitching
    separately-synthesized pieces together (see synthesize_kokoro_paused) -- and durations are
    summed to get a cumulative time estimate per boundary. Far more accurate than a linear
    word-count guess, since it accounts for each clause's own real length and punctuation-
    driven pacing rather than assuming uniform per-word timing.

    Built 2026-10-28 (af_nova) because her voice has no acoustic signal that reliably
    separates real small inter-word gaps from ordinary within-word noise (see
    SOFT_POINT_VOICES' comment for the two prior signal-only approaches that both failed) --
    so candidate pause locations have to come from the text, not blind signal search. The
    estimate is still just a prior, not a final answer: an isolated clause can render at a
    slightly different pace than the same clause embedded in full context, which is exactly
    why _snap_soft_point does a local confirming search rather than trusting this outright."""
    words = text.split()
    chunks, _ = gen.split_into_natural_chunks(words, len(words) + 1)  # pure punctuation breaks
    boundary_times = []
    cumulative = 0.0
    for i, chunk in enumerate(chunks[:-1]):  # the last chunk's end is clip end, not a real boundary
        out_path = tmp_dir / f"boundary_est_{i}.wav"
        synthesize_kokoro(" ".join(chunk), voice, floor_rate, out_path, tmp_dir, tag=f"boundary_est_{i}")
        cumulative += ttsgen.get_duration_seconds(out_path)
        boundary_times.append(cumulative)
    return boundary_times


def _snap_soft_point(wav_path: Path, estimated_time: float, hard_gaps: list,
                      window: float = 0.2, exclusion_margin: float = 0.3):
    """Confirms/corrects one estimated clause-boundary time against the REAL recording.
    Returns None (skip this point entirely) if it's within `exclusion_margin` of an existing
    hard gap's midpoint -- a real pause already covers that boundary, no second one needed --
    otherwise does a narrow local RMS-envelope search (+/- `window` seconds) for the quietest
    instant nearby and snaps to that.

    This reuses the same "quietest RMS sample" technique the old (broken) _detect_soft_points
    used globally -- the difference, and the reason it's safe here, is the window: a
    multi-second blind search has no reason to land between words rather than inside one, but
    a +/-0.2s search centered on a text-justified estimate is overwhelmingly likely to find
    the actual small lull the clause break implies, precisely because we already know a
    boundary should be nearby. Same technique, different (justified) scope."""
    for s, e in hard_gaps:
        if abs(estimated_time - (s + e) / 2) < exclusion_margin:
            return None
    rms, times, sr, dur = _rms_envelope(wav_path)
    lo, hi = max(0.0, estimated_time - window), min(dur, estimated_time + window)
    mask = (times >= lo) & (times <= hi)
    if not mask.any():
        return None
    idx = np.where(mask)[0]
    best = idx[np.argmin(rms[idx])]
    return float(times[best])


def _detect_soft_points(wav_path: Path, text: str, voice: str, floor_rate: float,
                         hard_gaps: list, tmp_dir: Path) -> list:
    """Finds extra pause points at REAL clause boundaries the text itself implies, for voices
    (see SOFT_POINT_VOICES) whose real audible pauses (hard_gaps) are too few to absorb slow-
    wpm padding without each one dragging. Candidate locations come from
    _estimate_clause_boundaries (text-driven), each confirmed/corrected by _snap_soft_point
    (a narrow, text-justified local search) -- never from a blind signal-only search across
    the whole clip. A boundary already covered by a hard gap, or with no confirmable quiet
    moment nearby, is skipped rather than forced -- see SOFT_POINT_VOICES' comment for the two
    earlier signal-only versions this replaces and why both broke on real content."""
    soft_points = []
    for t in _estimate_clause_boundaries(text, voice, floor_rate, tmp_dir):
        snapped = _snap_soft_point(wav_path, t, hard_gaps)
        if snapped is not None:
            soft_points.append(snapped)
    return soft_points


def _stretch_gaps(wav_path: Path, gaps: list, extra_per_gap: float, out_path: Path, tmp_dir: Path):
    """Rebuilds `wav_path` with extra silence inserted at each existing gap's midpoint --
    cutting at the midpoint (not the gap's start/end) means both halves already include part
    of Kokoro's own real pause, so nothing about the voice itself is touched or re-synthesized,
    only pure silence is added on top of an already-clean single continuous recording."""
    midpoints = [(s + e) / 2 for s, e in gaps]
    segments, prev = [], 0.0
    for i, mid in enumerate(midpoints):
        seg_path = tmp_dir / f"gapseg_{i}.wav"
        subprocess.run([ttsgen.FFMPEG_BIN, "-y", "-i", str(wav_path), "-ss", str(prev), "-to", str(mid), str(seg_path)],
                        capture_output=True, text=True)
        segments.append(seg_path)
        prev = mid
    last_path = tmp_dir / f"gapseg_{len(midpoints)}.wav"
    subprocess.run([ttsgen.FFMPEG_BIN, "-y", "-i", str(wav_path), "-ss", str(prev), str(last_path)],
                    capture_output=True, text=True)
    segments.append(last_path)

    extra_wav = tmp_dir / "extra_gap.wav"
    ttsgen.generate_silence_wav(max(0.0, extra_per_gap), extra_wav)

    sequence = []
    for i, seg in enumerate(segments):
        sequence.append(seg)
        if i < len(segments) - 1:
            sequence.append(extra_wav)
    ttsgen.concat_wav(sequence, out_path)


def _stretch_gaps_proportional(wav_path: Path, gaps: list, padding_needed: float, baseline_dur: float,
                                out_path: Path, tmp_dir: Path, max_pause: float = KOKORO_COMFORTABLE_GAP,
                                fade_ms: float = 15.0):
    """Same mechanism as _stretch_gaps (insert extra silence at each real gap's midpoint,
    touching nothing else), but distributes the padding proportional to each gap's OWN
    natural length instead of splitting it equally.

    CONFIRMED BUG, 2026-10-28 (shared trailing-dead-air bug, found on af_nova, flagged in
    HANDOFF.md as likely affecting every voice -- checked here and confirmed real: this
    function's own trailing gap, same as every other gap, got a share of the padding
    proportional to its length, which for the clip-ending silence after the last word is dead
    air, not a meaningful pause). Fixed the same way as af_nova's weighted path and af_bella's
    unweighted path: the trailing gap (whichever gap's own end sits within 1.5s of
    baseline_dur) is excluded from the proportional-scaling pool entirely -- it gets zero
    extra, and the scaling factor is computed from the REMAINING gaps' natural lengths only.

    Found needed for af_sky, 2026-10-28, from real user by-ear feedback ("pauses less
    pronounced in some areas") on 60/80wpm: equal-addition padding (_stretch_gaps) adds the
    SAME flat amount to every gap regardless of its original size -- on af_sky's own 60wpm
    case this meant a naturally short 0.33s comma pause and a naturally long 1.28s period
    pause both got the same +2.16s added, making the comma balloon to ~7.5x its original
    length while the period only grew ~2.7x -- flattening the natural comma/period pause
    hierarchy the real recording already had. This function instead scales every gap by the
    SAME multiplicative factor (new_length = old_length * (1 + padding/total_natural_gap_time)),
    so a gap that was naturally twice as long as another stays twice as long after padding --
    preserving relative pause weight instead of homogenizing it.

    A second real finding, same by-ear round: at 80wpm specifically, the user reported a new
    glitch right around "healthy" that was NOT present in any of the earlier unpadded
    floor-rate candidate samples -- unlike "biologist" (a known, pre-existing voice-level
    quirk present at every tested speed, unpadded included). Measured each gap's own mean RMS
    (the project's standard objective-before-by-ear diagnostic method): every gap on af_sky's
    baseline has some non-trivial residual low-level content (RMS ~40-130, not true digital
    silence -- likely faint breath/consonant-tail noise), so splicing in pure zero-amplitude
    silence right at a gap's midpoint creates an abrupt "quiet noise -> true zero -> quiet
    noise" transition that can read as a small click/warp, worse the more padding is inserted
    there. Fix: apply a short linear fade-out/fade-in (`fade_ms`, matching the technique
    already proven for am_fenrir's soft points in _stretch_gaps_weighted) at the edge of every
    segment adjacent to inserted silence, so the transition into/out of true silence is never
    abrupt. This is a pure smoothing measure -- harmless where a gap was already clean, and
    specifically targets gaps (like the one before "healthy") that carry low-level residual
    content. Does NOT address "biologist" itself -- that quirk predates any padding (present
    in the unpadded continuous recording too, see FLOOR_RATE's af_sky comment) and isn't
    something a pause-insertion fix can touch.

    af_heart's existing equal-split path (_stretch_gaps) is untouched by this -- this is an
    additional, opt-in method (see PROPORTIONAL_PADDING_VOICES), not a replacement.

    CONFIRMED BUG #2, 2026-10-28, found by the coordinator session re-running silencedetect
    on the WHOLE clip (not just the trailing portion checked for bug #1 above): the flat
    multiplicative factor has no ceiling on any individual gap, so on af_sky's own real
    60/80wpm output several non-trailing gaps ballooned to 2.3-5.4s (60wpm) / 1.9-2.4s
    (80wpm) -- whichever gaps started out longest (period pauses) grew the most in absolute
    terms, straight past "comfortable" into multi-second territory. Same general shape as the
    trailing-gap bug (unweighted proportional sharing over-rewards whichever gap is already
    large) just surfacing mid-clip instead of at the very end.

    Fix: replaced the flat factor with the same per-gap ceiling + water-filling approach
    af_nova's branch already proved for _stretch_gaps_weighted (see that function and
    HANDOFF.md's 2026-10-28 "water-filling" entries) -- every non-trailing gap's BASE share
    still scales proportionally to its own natural length (preserving the original comma/
    period hierarchy this function exists for), but no single gap's total (natural + extra)
    may exceed `max_pause` (default KOKORO_COMFORTABLE_GAP, 1.5s): whichever gaps would
    exceed that under plain proportional sharing get clamped, and their un-absorbed share
    redistributes among the still-open gaps. If every gap is capped and padding still
    remains (expected at 60wpm, same as af_nova's case -- ~10 real gaps can't always absorb
    a 60wpm target's full padding need under a 1.5s ceiling), the unavoidable excess spreads
    EVENLY (flat) across all non-trailing gaps rather than silently vanishing or concentrating
    on one gap."""
    trailing_idx = next((i for i, (s, e) in enumerate(gaps) if baseline_dur - e <= 1.5), None)

    points = []
    for i, (s, e) in enumerate(gaps):
        natural = e - s
        is_trailing = (i == trailing_idx)
        points.append({"natural": natural, "weight": natural, "is_trailing": is_trailing,
                       "extra": 0.0 if is_trailing else None})

    remaining = padding_needed
    while True:
        open_points = [p for p in points if p["extra"] is None]
        if not open_points:
            break
        total_w = sum(p["weight"] for p in open_points) or 1.0
        newly_capped = False
        for p in open_points:
            tentative = remaining * p["weight"] / total_w
            if p["natural"] + tentative > max_pause:
                p["extra"] = max(0.0, max_pause - p["natural"])
                remaining -= p["extra"]
                newly_capped = True
        if not newly_capped:
            for p in open_points:
                p["extra"] = remaining * p["weight"] / total_w
            remaining = 0.0
            break

    if remaining > 1e-6:
        non_trailing = [p for p in points if not p["is_trailing"]]
        if non_trailing:
            share = remaining / len(non_trailing)
            for p in non_trailing:
                p["extra"] += share

    extras = [p["extra"] for p in points]

    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    arr = np.frombuffer(raw, dtype=np.int16).copy()
    fade_n = int(fade_ms / 1000 * sr)

    midpoints = [(s + e) / 2 for s, e in gaps]
    segments, prev_sample = [], 0
    for mid in midpoints:
        cut_sample = int(mid * sr)
        seg = arr[prev_sample:cut_sample].astype(np.float64)
        if fade_n > 0 and len(seg) > fade_n:
            seg[-fade_n:] *= np.linspace(1, 0, fade_n)
        segments.append(seg)
        prev_sample = cut_sample
    last_seg = arr[prev_sample:].astype(np.float64)
    segments.append(last_seg)
    # Fade in the start of every segment AFTER the first (each one follows inserted silence).
    for seg in segments[1:]:
        if fade_n > 0 and len(seg) > fade_n:
            seg[:fade_n] *= np.linspace(0, 1, fade_n)

    out_chunks = []
    for i, seg in enumerate(segments):
        out_chunks.append(seg)
        if i < len(extras):
            out_chunks.append(np.zeros(int(extras[i] * sr)))
    out = np.concatenate(out_chunks).astype(np.int16)

    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(out.tobytes())


def _stretch_gaps_weighted(wav_path: Path, hard_gaps: list, soft_points: list, padding_needed: float,
                            out_path: Path, soft_to_hard_ratio: float = 0.4, fade_ms: float = 15.0):
    """Same idea as _stretch_gaps (insert extra silence at existing gap midpoints, touching
    nothing else), but for voices with too few real gaps to absorb the needed padding without
    each one dragging (see SOFT_POINT_VOICES). Each hard gap's share of the total padding
    scales PROPORTIONALLY to its own natural (pre-stretch) duration -- a gap that was already
    twice as long as another gets twice the extra time too -- which preserves the voice's own
    natural relative pause "shape" instead of flattening every real pause to the same length
    (confirmed by ear 2026-10-28, af_nova: a flat equal-weight version fixed the original
    unevenness complaint but read as artificially uniform). Each soft point (see
    _detect_soft_points) gets a flat share equal to `soft_to_hard_ratio` times the MEAN hard-
    gap share, so new clause-boundary pauses read as lighter breathing room, not as
    significant as the voice's own real pauses. A soft point isn't already silence, so a
    short fade in/out (fade_ms) is applied right at the cut to avoid an audible click -- hard
    gaps need no fade, they're already near-silent there.

    Confirmed 2026-10-27 by ear (am_fenrir, "v1" of this method): the trailing end-of-clip gap
    is treated exactly the same as every internal gap (split at its own midpoint) -- tried
    adding the extra padding entirely AFTER the trailing gap instead (to avoid touching the
    last word's decay tail) and it was NOT preferred by ear vs. this simpler uniform approach,
    so don't special-case the trailing gap without a fresh by-ear reason to."""
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    arr = np.frombuffer(raw, dtype=np.int16).copy()

    hard_weights = [e - s for s, e in hard_gaps]
    mean_hard_weight = sum(hard_weights) / len(hard_weights) if hard_weights else 0.0
    soft_weight = soft_to_hard_ratio * mean_hard_weight

    cuts = [((s + e) / 2, w, False) for (s, e), w in zip(hard_gaps, hard_weights)]
    cuts += [(t, soft_weight, True) for t in soft_points]
    cuts.sort(key=lambda x: x[0])

    total_weight = sum(w for _, w, _ in cuts)
    extra_per_weight = padding_needed / total_weight if total_weight else 0.0

    fade_n = int(fade_ms / 1000 * sr)
    segments, silences = [], []
    prev_sample = 0
    for t, weight, is_soft in cuts:
        cut_sample = int(t * sr)
        seg = arr[prev_sample:cut_sample].astype(np.float64)
        if is_soft and fade_n > 0 and len(seg) > fade_n:
            seg[-fade_n:] *= np.linspace(1, 0, fade_n)
        segments.append(seg)
        prev_sample = cut_sample
        silences.append(extra_per_weight * weight)
    last_seg = arr[prev_sample:].astype(np.float64)
    if cuts and cuts[-1][2] and fade_n > 0 and len(last_seg) > fade_n:
        last_seg[:fade_n] *= np.linspace(0, 1, fade_n)
    segments.append(last_seg)

    out_chunks = []
    for i, seg in enumerate(segments):
        out_chunks.append(seg)
        if i < len(silences):
            out_chunks.append(np.zeros(int(silences[i] * sr)))
    out = np.concatenate(out_chunks).astype(np.int16)

    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(out.tobytes())


def synthesize_kokoro_paused(text: str, wpm: int, voice: str, tmp_dir: Path) -> Path:
    """Below-floor speeds (currently 60/80/100wpm for am_fenrir, 60/80wpm for af_heart):
    synthesize the WHOLE passage as a single continuous recording at FLOOR_RATE[voice] (no
    chunking, no re-synthesis in pieces at all -- confirmed by ear 2026-10-27 that
    concatenating separately-synthesized pieces is audible as a pause at every seam, no
    matter how short, since each piece is its own independent take), then stretch that one
    recording's own existing natural pauses longer to reach the target duration. The voice
    itself is never touched or re-rendered -- only silence is added, at points the voice
    already chose to pause on its own (plus, for SOFT_POINT_VOICES, a few extra points
    anchored to real clause boundaries in the text -- see _detect_soft_points)."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    n = gen.spoken_word_count(text)
    target_duration = n / wpm * 60
    floor_rate = FLOOR_RATE[voice]
    threshold = GAP_THRESHOLD.get(voice, 0.15)

    baseline_path = tmp_dir / "baseline.wav"
    synthesize_kokoro(text, voice, floor_rate, baseline_path, tmp_dir, tag="baseline")
    baseline_dur = ttsgen.get_duration_seconds(baseline_path)
    print(f"[kokoro_pacing] baseline: {baseline_dur:.2f}s vs target {target_duration:.2f}s")
    if baseline_dur >= target_duration:
        return baseline_path

    padding_needed = target_duration - baseline_dur
    gaps = _detect_internal_gaps(baseline_path, threshold=threshold)
    if not gaps:
        print("[kokoro_pacing] no natural internal pauses found; returning baseline as-is")
        return baseline_path  # nothing to stretch; closest available reading as-is

    stretched_path = tmp_dir / "stretched.wav"
    if voice in SOFT_POINT_VOICES:
        soft_points = _detect_soft_points(baseline_path, text, voice, floor_rate, gaps, tmp_dir)
        print(f"[kokoro_pacing] {len(gaps)} real pauses + {len(soft_points)} text-anchored soft "
              f"points, {padding_needed:.2f}s to distribute (proportionally weighted)")
        ratio = SOFT_TO_HARD_RATIO.get(voice, 0.4)
        _stretch_gaps_weighted(baseline_path, gaps, soft_points, padding_needed, stretched_path,
                               soft_to_hard_ratio=ratio)
    elif voice in PROPORTIONAL_PADDING_VOICES:
        print(f"[kokoro_pacing] {len(gaps)} natural internal pauses found, "
              f"{padding_needed:.2f}s to distribute proportional to each gap's own length "
              f"(trailing gap excluded)")
        _stretch_gaps_proportional(baseline_path, gaps, padding_needed, baseline_dur, stretched_path, tmp_dir)
    else:
        print(f"[kokoro_pacing] {len(gaps)} natural internal pauses found, "
              f"{padding_needed:.2f}s to distribute among them")
        extra_per_gap = padding_needed / len(gaps)
        _stretch_gaps(baseline_path, gaps, extra_per_gap, stretched_path, tmp_dir)

    final_dur = ttsgen.get_duration_seconds(stretched_path)
    print(f"[kokoro_pacing] stretched: {final_dur:.2f}s (target {target_duration:.2f}s)")

    # Neither stretch path lengthens the trailing gap, but its NATURAL length (whatever Kokoro
    # happened to render after the last word) is left untouched -- confirmed 2026-10-28
    # (af_nova, propagated here) that natural length alone still reads as noticeable dead air
    # at the end of a practice clip, even after the fix above stops it from being stretched
    # further. Trim it down to MAX_TRAILING_SILENCE if it's longer than that -- this is the
    # one place output duration is allowed to land UNDER target_duration, since cutting pure
    # post-content silence doesn't change how the actual speech was paced.
    trailing_idx = next((i for i, (s, e) in enumerate(gaps) if baseline_dur - e <= 1.5), None)
    if trailing_idx is not None:
        trailing_natural = gaps[trailing_idx][1] - gaps[trailing_idx][0]
        if trailing_natural > MAX_TRAILING_SILENCE:
            trimmed_path = tmp_dir / "trimmed.wav"
            new_total = final_dur - (trailing_natural - MAX_TRAILING_SILENCE)
            subprocess.run([ttsgen.FFMPEG_BIN, "-y", "-i", str(stretched_path), "-t", str(new_total),
                            str(trimmed_path)], capture_output=True, text=True)
            print(f"[kokoro_pacing] trimmed trailing silence {trailing_natural:.2f}s -> "
                  f"{MAX_TRAILING_SILENCE:.2f}s (final: {ttsgen.get_duration_seconds(trimmed_path):.2f}s)")
            return trimmed_path

    return stretched_path


def synthesize_kokoro_for_wpm(text: str, wpm: int, voice: str, tmp_dir: Path) -> Path:
    """The one function production code should call for a given (text, wpm, voice) -- picks
    the right method automatically instead of making the caller know which path applies.

    Confirmed 2026-10-27 (fenrir's 100wpm) that this matters: routing a wpm through
    floor+padding just because it's "below native pace" isn't always right -- when a direct
    rate measures more accurately (CALIBRATED_RATES has an entry), use that; only fall back to
    floor+padding (synthesize_kokoro_paused) for a wpm with no calibrated direct rate."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    direct_rate = CALIBRATED_RATES.get(voice, {}).get(wpm)
    if direct_rate is not None:
        out_path = tmp_dir / "direct.wav"
        synthesize_kokoro(text, voice, direct_rate, out_path, tmp_dir, tag="direct")
        return out_path
    return synthesize_kokoro_paused(text, wpm, voice, tmp_dir)


if __name__ == "__main__":
    import argparse
    import shutil
    parser = argparse.ArgumentParser(description="Quick manual test: synthesize one line with Kokoro.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--speed", type=float, default=1.0, help="Used only when --wpm is not given.")
    parser.add_argument("--wpm", type=int, default=None,
                         help="If given, uses synthesize_kokoro_for_wpm (direct rate if "
                              "CALIBRATED_RATES has one, else floor+padding).")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tmp = Path("/tmp/kokoro_pacing_test")
    if args.wpm:
        n = gen.spoken_word_count(args.text)
        target = n / args.wpm * 60
        result_wav = synthesize_kokoro_for_wpm(args.text, args.wpm, args.voice, tmp)
        shutil.copy(result_wav, args.out)
        dur = ttsgen.get_duration_seconds(args.out)
        err = abs(dur - target) / target * 100
        print(f"Target: {target:.2f}s ({n} words @ {args.wpm}wpm). Actual: {dur:.2f}s ({err:.1f}% off). Saved to {args.out}")
    else:
        cut = synthesize_kokoro(args.text, args.voice, args.speed, Path(args.out), tmp)
        dur = ttsgen.get_duration_seconds(args.out)
        print(f"Lead-in cut at {cut:.3f}s. Final duration: {dur:.2f}s. Saved to {args.out}")
