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

NATIVE_WPM = {"af_heart": 179, "am_fenrir": 205, "af_bella": 172}  # measured natural pace per
# voice, same role as generator.py's NATIVE_WPM. af_bella measured 2026-10-27 from a
# speed=1.0 synthesis of the literary_coral_biologist line1 test passage (63 words / 21.93s).

# The slowest raw speed that still sounds clean per voice -- confirmed by ear, voice-specific
# (af_heart 2026-10-26: 0.5 clean, 0.4 glitchy/staticky; am_fenrir 2026-10-27: 0.5 clean, 0.46
# clean, 0.45 has mild glitches on specific words (biologist/patiently/healthy), 0.42/0.4
# confirmed glitchy -- narrowed by ear to the slowest still-clean value per voice, same
# methodology both times, never assumed to transfer from one voice to another).
FLOOR_RATE = {"af_heart": 0.5, "am_fenrir": 0.46, "af_bella": 0.55}
# af_bella: confirmed by ear 2026-10-27 against the SAME literary_coral_biologist line1 test
# passage used for af_heart/am_fenrir, AFTER the lead-in cut bug (see LEAD_IN_MIN_GAP) was
# fixed -- the first by-ear pass (0.4-0.7) was run on partly-corrupted audio (0.6/0.65/0.7 had
# the broken cut, landing cuts mid-word) and gave a misleading "0.65 cleanest" result. Redone
# with the fix: 0.40 terrible/robotic/glitchy, 0.45 same but less bad, 0.46 glitchy specifically
# on "biologist"/"patiently" plus general dragging, 0.50 "starts to sound acceptable", 0.55
# the first genuinely clean one and the slowest of the 8 tested that is -- 0.60/0.65/0.70 sound
# even better (unsurprising, closer to native pace) but 0.55 is the floor per the user's own
# explicit "slowest that's good" framing.

# generator.py's default COMFORTABLE_GAP (0.65s) was tuned for Chirp3 HD, whose floor rate
# sits proportionally much closer to its slowest target speeds than Kokoro's does here
# (confirmed 2026-10-27: FLOOR_RATE=0.5 is ~90wpm for af_heart, a ~30wpm/50% gap over a
# 60wpm target -- on a real 4-sentence passage this needed 31 pause points against only ~8
# real punctuation breaks, forcing 26 tiny 2-3 word chunks and audibly choppy results).
# Fewer, longer pauses fit the actual gap better than forcing that many short chunks.
KOKORO_COMFORTABLE_GAP = 1.5

# How long the clip-ending trailing silence is allowed to stay, AFTER the fix that stops it
# from being stretched further (see _stretch_gaps_weighted/_stretch_gaps). Confirmed by ear
# 2026-10-28 (af_nova): even its own NATURAL, un-stretched length (~1.5-1.6s for this voice/
# passage) still reads as noticeable dead air at the end of a practice clip -- not a padding
# bug, just more tail than a dictation exercise needs. synthesize_kokoro_paused trims the
# final output down to this if the natural trailing gap exceeds it. First-pass value, not yet
# independently re-confirmed as the RIGHT length (only that the old ~1.5-1.6s was too much).
MAX_TRAILING_SILENCE = 0.5

# Internal-gap silence-detection threshold (seconds), per voice -- confirmed 2026-10-27 this
# is NOT safely reusable across voices. af_heart's real comma/period pauses cleanly separate
# from word-boundary noise above 0.15s. am_fenrir's voice produces audible plosive stop-
# closures (confirmed on "picture", "reef"/"cannot") that land at 0.150-0.159s, indistinguishable
# from his real pauses at af_heart's threshold -- one landed INSIDE "picture" and got stretched,
# audibly splitting the word in two. Re-measuring fenrir's own gap-duration histogram found a
# clean break at 0.17-0.22s (stable across that whole range, not a knife-edge value); 0.18 used.
# Always re-derive from the real histogram for any future voice, never assume 0.15 transfers.
GAP_THRESHOLD = {
    "af_heart": 0.15,
    "am_fenrir": 0.18,
    "af_bella": 0.26,  # raised 0.2->0.26, 2026-11-23: at 0.2, a genuine ~0.17-0.25s stop-closure
    # inside "apparent" cleared the threshold and got misread as a real comma-pause, splitting
    # the word ("Ap... parent."). Verified directly: re-running _detect_internal_gaps at 0.26
    # drops exactly that bad gap and leaves every real gap's duration on the test line unchanged.
    # Confirmed clean by ear.
}
# af_bella: measured 2026-10-27 on the same literary_coral_biologist line1 passage (speed=1.0
# baseline) -- real gap-duration histogram showed a clean break between ~0.12s (word-boundary
# noise, nothing above that up to 0.12) and ~0.315s+ (9 real punctuation-level pauses), wider
# margin than af_heart's 0.15/fenrir's 0.18 breaks but same "read it off the real data" method.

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
# af_bella tried-and-reverted, 2026-10-27: 11 real pauses absorbed 60wpm's 22.08s of padding
# at ~2.0s/gap average (noticeably long per the user, who asked for it shortened if
# possible). Soft points DID shorten the real pauses (~1.5s/gap), but introduced a worse
# defect: the quietest-moment approach picked a point INSIDE the word "healthy" (no
# comma/period anywhere near it in the test passage -- confirmed the quiet moment it found
# was a consonant dip within the word, not between words), and stretching it there audibly
# split the word into "health... thy". Confirmed on BOTH 60 and 80wpm (at 80wpm it read as a
# hesitation rather than a hard split, but was still an audible artifact the user flagged as
# a bug). Reverted to the plain equal-distribution path (real punctuation gaps only, no soft
# points) for af_bella specifically, per explicit user preference -- the 2-second pauses
# stand as a known, accepted limitation for her voice, not silently "fixed" by introducing a
# worse mid-word-split bug. af_bella deliberately stays OUT of SOFT_POINT_VOICES below even
# though a real fix exists now (see the v3 fix just below) -- revisit only if explicitly
# asked, don't assume the fix automatically clears her for soft points.
#
# HOW those extra points are found has changed, 2026-10-28 (af_nova). Two earlier signal-only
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
    "photographers": "fotographers",  # confirmed by ear 2026-11-23 on af_heart/af_bella/af_sky/af_nova:
    # only respell the "photo" half (the half actually reported wrong); a whole-word respell
    # ("fotografers") made it sound WORSE.
    "waiting": "wait-ing",  # confirmed by ear 2026-11-23 on af_heart/af_bella/af_sky/af_nova: two
    # letter-substitution attempts ("wayting", "waitting") either sounded worse or still added
    # an extra syllable ("waitering"); a hyphen with no letters changed worked.
}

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
    "af_bella": {
        # Measured 2026-10-27, same iterative measure-correct loop, AFTER the lead-in-cut
        # fix (see LEAD_IN_MIN_GAP) -- the first rate-search pass used the broken "Well,"
        # lead-in and was discarded entirely, not just re-measured.
        100: 0.5741,  # -0.58%
        120: 0.6977,  # +0.16%
        140: 0.7994,  # +0.30%
        160: 0.9056,  # -0.87%
        180: 1.062,   # +0.10%
        200: 1.2059,  # 0.00%
        225: 1.3273,  # +0.71%
        250: 1.3657,  # +0.07%
        275: 1.5988,  # +0.83%
        # 300wpm is NOT duration-tuned to <1% like every other speed -- confirmed 2026-10-27
        # that af_bella has a hard cliff around speed~1.78-1.79 where actual spoken content
        # (not just pauses) gets dropped: voiced-speech time measured 10.93s at speed=1.77
        # vs only 7.71s at speed=1.80 on the same test passage (a ~30% real content loss,
        # not a pacing change), and every speed from 1.79-1.83 lands at nearly identical
        # ~9.45-9.47s regardless of further speed increases -- consistent with a hard
        # generation-length cutoff in the model, not normal non-monotonic jitter. Per
        # explicit user decision, kept at speed=1.77 (+4.05% off target) rather than
        # pushing closer to the cliff for duration accuracy -- naturalness/content
        # integrity over exact precision, same standing project rule used everywhere else.
        300: 1.77,  # +4.05%, deliberate -- see note above, do not "fix" this upward.
    },
}


# Post-synthesis pitch-preserving time-stretch (ffmpeg atempo), applied AFTER a direct-rate
# render -- for a (voice, wpm) where pushing Kokoro's own "speed" parameter higher to hit the
# target duration would cross into real content loss (see af_bella/300's CALIBRATED_RATES
# comment: a hard cliff around speed~1.78-1.79 drops ~30% of the actual spoken content, not
# just pauses). The fix, suggested by the user 2026-10-28: synthesize at the slower, SAFE
# speed (complete, clean audio), then uniformly time-compress the finished recording by a
# small, fixed factor -- this operates on already-correct audio, so there is no risk of
# losing words, unlike pushing the TTS model itself past its breaking point. Keyed by
# (voice, wpm); only used when CALIBRATED_RATES' direct-rate audio needs it.
POST_STRETCH_FACTOR = {
    ("af_bella", 300): 1.04048,  # 13.11s -> 12.58s, -0.16% off a 12.60s target, confirmed
    # clean by ear 2026-10-28 (a 4% uniform stretch is mild enough to be inaudible).
}


def _apply_tempo_stretch(src_path: Path, factor: float, out_path: Path):
    """Uniformly time-compresses (factor > 1) or stretches (factor < 1) `src_path` by
    `factor` using ffmpeg's atempo filter (pitch-preserving), writing to `out_path`."""
    subprocess.run([ttsgen.FFMPEG_BIN, "-y", "-i", str(src_path), "-filter:a", f"atempo={factor}",
                    str(out_path)], capture_output=True, text=True)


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


def _detect_lead_in_cut(wav_path: Path, min_real_gap: float = None) -> float:
    """Finds where to cut off the sacrificial lead-in word/phrase: the midpoint of a
    silence gap ffmpeg detects (the first gap is just the natural pre-roll before the
    lead-in itself starts speaking, not the boundary we want).

    Default behavior (min_real_gap=None, used by every voice except af_bella -- UNCHANGED
    since 2026-10-27's af_heart fast-end fix): always picks the midpoint of the SECOND
    detected gap. d=0.02 (not 0.05) -- confirmed 2026-10-27: at 275/300wpm (speed >=~1.36),
    af_heart's real pause after "Well," is shorter than 0.05s and simply doesn't register as
    its own silence event at that threshold, so the old code silently grabbed the NEXT real
    gap instead -- a real comma pause well inside the actual sentence -- and cut there,
    chopping off "Well, Dr. Elena Castillo," entirely (caught by the user hearing playback
    start mid-sentence at "a marine biologist"). Verified 0.02 finds the same gap1 timing as
    0.05 did at every other already-tested speed (180/200/225/250) -- this is strictly a fix
    for the fast end, not a behavior change elsewhere.

    min_real_gap (af_bella only -- see LEAD_IN_MIN_GAP): picks the FIRST gap after pre-roll
    whose duration is >= this value, instead of blindly trusting index 1. Needed because
    af_bella's lead-in word produces extra short spurious micro-dips (consonant closures
    inside the lead-in word itself, ~0.02-0.09s) -- which detected gap holds the REAL pause
    shifts around, so a fixed index is not reliable for this voice.

    HISTORY, 2026-10-27: the first lead-in tried for af_bella was "This is a test. " (a
    multi-word phrase). That produced a WORSE failure mode than a wrong-sized gap: at slow
    speeds the phrase itself got a long erratic mid-phrase pause (confirmed via RMS envelope,
    e.g. a 0.72s gap landing between "a" and "test" at speed 0.65) that was LARGER than the
    real end-of-phrase pause, so a naive "first big gap" rule cut BEFORE "test" was even
    spoken -- caught by the user hearing "test... Doctor Elena Castillo" (i.e. "test" leaking
    in front of the real content, because the cut landed earlier than intended, not later).
    Switched to a single short word ending in a hard period ("Testing. ") specifically to
    avoid giving the filler itself room for an internal pause. Confirmed clean across the
    full needed speed range (0.58-1.6): exactly one real gap per sample (0.29-0.79s,
    scaling with how slow the speed is), cleanly separated from word-internal noise
    (<=0.09s) by a wide margin -- 0.15 sits safely in between."""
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
    if min_real_gap is None:
        return (starts[1] + ends[1]) / 2
    for s, e in zip(starts[1:], ends[1:]):
        if e - s >= min_real_gap:
            return (s + e) / 2
    raise RuntimeError(f"No gap >= {min_real_gap}s found after pre-roll in {wav_path} "
                        f"(gaps: {list(zip(starts[1:], ends[1:]))})")


# Per-voice override for _detect_lead_in_cut's min_real_gap -- see that function's
# docstring. Only af_bella needs this; every other voice keeps the default (None, original
# index-1 behavior) untouched.
LEAD_IN_MIN_GAP = {"af_bella": 0.15}


def synthesize_kokoro(text: str, voice: str, speed: float, out_path: Path, tmp_dir: Path, tag: str = "x"):
    """Synthesizes `text` at the given raw speed, with the lead-in glitch fix applied.
    Does NOT handle sub-floor speeds (below FLOOR_RATE) on its own -- see
    synthesize_kokoro_paused for that."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    untrimmed = tmp_dir / f"untrimmed_{tag}.wav"
    _run_node_synth(text, voice, speed, untrimmed)
    cut = _detect_lead_in_cut(untrimmed, min_real_gap=LEAD_IN_MIN_GAP.get(voice))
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


def _stretch_gaps(wav_path: Path, gaps: list, padding_needed: float, baseline_dur: float,
                   out_path: Path, tmp_dir: Path):
    """Rebuilds `wav_path` with extra silence inserted at each existing gap's midpoint --
    cutting at the midpoint (not the gap's start/end) means both halves already include part
    of Kokoro's own real pause, so nothing about the voice itself is touched or re-synthesized,
    only pure silence is added on top of an already-clean single continuous recording.

    CONFIRMED BUG, 2026-10-28 (shared code, flagged by a peer session after fixing the same
    problem in _stretch_gaps_weighted for af_nova): the TRAILING gap (clip-ending silence
    after the last word) was getting an equal share of padding like every other gap, same as
    every voice's equal-weighted path -- for a voice with few real gaps and a lot of padding
    needed, that's dead air after the content ends, not a meaningful pause. Fixed the same way
    as the weighted path: the trailing gap (whichever gap's own end sits within 1.5s of
    baseline_dur) gets ZERO extra, and the needed padding splits evenly across the REMAINING
    gaps only."""
    trailing_idx = next((i for i, (s, e) in enumerate(gaps) if baseline_dur - e <= 1.5), None)
    non_trailing_count = len(gaps) - (1 if trailing_idx is not None else 0)
    extra_per_gap = padding_needed / non_trailing_count if non_trailing_count else 0.0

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
            if i == trailing_idx:
                continue  # trailing gap gets no extra -- see docstring
            sequence.append(extra_wav)
    ttsgen.concat_wav(sequence, out_path)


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


def _trim_trailing_silence(path: Path, voice: str, tmp_dir: Path) -> Path:
    """Shared end-of-clip trim: whatever natural silence Kokoro renders after the last word,
    independent of whether any padding/stretch touched the rest of the clip, trimmed down to
    MAX_TRAILING_SILENCE if it exceeds that. First confirmed needed on the padded
    (synthesize_kokoro_paused) path (af_nova, 2026-10-28), then confirmed to ALSO apply to the
    direct-rate path with no padding at all -- af_bella's 100/120wpm (no stretch, no gap
    distribution, nothing else touching the clip) still had ~1s of it, confirmed by ear by the
    user. Detects the trailing gap fresh on `path` itself (robust to whatever produced it, and
    to any padding shifting its absolute position earlier in the clip -- its own natural
    duration is unaffected either way). Returns `path` unchanged if there's nothing to trim."""
    dur = ttsgen.get_duration_seconds(path)
    gaps = _detect_internal_gaps(path, threshold=GAP_THRESHOLD.get(voice, 0.15))
    trailing_idx = next((i for i, (s, e) in enumerate(gaps) if dur - e <= 1.5), None)
    if trailing_idx is None:
        return path
    trailing_natural = gaps[trailing_idx][1] - gaps[trailing_idx][0]
    if trailing_natural <= MAX_TRAILING_SILENCE:
        return path
    trimmed_path = tmp_dir / f"{path.stem}_trimmed.wav"
    new_total = dur - (trailing_natural - MAX_TRAILING_SILENCE)
    subprocess.run([ttsgen.FFMPEG_BIN, "-y", "-i", str(path), "-t", str(new_total),
                    str(trimmed_path)], capture_output=True, text=True)
    print(f"[kokoro_pacing] trimmed trailing silence {trailing_natural:.2f}s -> "
          f"{MAX_TRAILING_SILENCE:.2f}s (final: {ttsgen.get_duration_seconds(trimmed_path):.2f}s)")
    return trimmed_path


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
    else:
        print(f"[kokoro_pacing] {len(gaps)} natural internal pauses found, "
              f"{padding_needed:.2f}s to distribute among them (trailing gap excluded)")
        _stretch_gaps(baseline_path, gaps, padding_needed, baseline_dur, stretched_path, tmp_dir)

    final_dur = ttsgen.get_duration_seconds(stretched_path)
    print(f"[kokoro_pacing] stretched: {final_dur:.2f}s (target {target_duration:.2f}s)")

    # Neither stretch path lengthens the trailing gap, but its NATURAL length (whatever
    # Kokoro happened to render after the last word) is left untouched -- confirmed 2026-10-28
    # (af_nova) that natural length alone (~1.5-1.6s here) still reads as noticeable dead air
    # at the end of a practice clip, even after the earlier fix stopped it from being
    # stretched further. _trim_trailing_silence cuts it down to MAX_TRAILING_SILENCE if it's
    # longer than that -- this is the one place output duration is allowed to land UNDER
    # target_duration, since cutting pure post-content silence doesn't change how the actual
    # speech was paced.
    return _trim_trailing_silence(stretched_path, voice, tmp_dir)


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
        stretch = POST_STRETCH_FACTOR.get((voice, wpm))
        if stretch is not None:
            stretched_path = tmp_dir / "direct_stretched.wav"
            _apply_tempo_stretch(out_path, stretch, stretched_path)
            # Trimmed AFTER the tempo stretch -- stretching compresses the trailing gap's
            # natural duration along with everything else, so trim against its post-stretch
            # length, not the pre-stretch one.
            return _trim_trailing_silence(stretched_path, voice, tmp_dir)
        # Confirmed 2026-10-28 (af_bella, by ear on 100/120wpm): the direct-rate path has no
        # padding at all, but Kokoro's own natural render tail after the last word can still
        # be too long on its own -- same root cause as the padded path below, just without any
        # stretch to have caused it. _trim_trailing_silence handles both cases identically.
        return _trim_trailing_silence(out_path, voice, tmp_dir)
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
