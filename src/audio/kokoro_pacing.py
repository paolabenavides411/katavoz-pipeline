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

NATIVE_WPM = {"af_heart": 179, "am_fenrir": 205, "af_nova": 212}  # measured natural pace per
# voice, same role as generator.py's NATIVE_WPM. af_nova measured 2026-10-27: speed=1.0 on the
# literary_coral_biologist line1 test passage (63 words) -> 17.86s -> 211.6wpm, rounded to 212.

# The slowest raw speed that still sounds clean per voice -- confirmed by ear, voice-specific
# (af_heart 2026-10-26: 0.5 clean, 0.4 glitchy/staticky; am_fenrir 2026-10-27: 0.5 clean, 0.46
# clean, 0.45 has mild glitches on specific words (biologist/patiently/healthy), 0.42/0.4
# confirmed glitchy -- narrowed by ear to the slowest still-clean value per voice, same
# methodology both times, never assumed to transfer from one voice to another).
# af_nova confirmed by ear 2026-10-28: 6 candidates sent (0.60 down to 0.40); user explicitly
# confirmed 0.5 is the slowest clean one and nothing slower (0.46/0.42/0.40) worked. Same
# floor value as af_heart, arrived at independently.
FLOOR_RATE = {"af_heart": 0.5, "am_fenrir": 0.46, "af_nova": 0.5}

# generator.py's default COMFORTABLE_GAP (0.65s) was tuned for Chirp3 HD, whose floor rate
# sits proportionally much closer to its slowest target speeds than Kokoro's does here
# (confirmed 2026-10-27: FLOOR_RATE=0.5 is ~90wpm for af_heart, a ~30wpm/50% gap over a
# 60wpm target -- on a real 4-sentence passage this needed 31 pause points against only ~8
# real punctuation breaks, forcing 26 tiny 2-3 word chunks and audibly choppy results).
# Fewer, longer pauses fit the actual gap better than forcing that many short chunks.
KOKORO_COMFORTABLE_GAP = 1.5

# Minimum width (seconds) a quiet region must span before _snap_soft_point trusts it as a
# real clause-boundary pause rather than a mid-word consonant closure -- see that function's
# 2026-11-15 bug note. Every real pause already measured anywhere in this project (hard gaps
# across every voice, af_nova's own by-ear-approved soft points) runs at least ~0.19s wide; a
# plosive/stop-consonant closure is reliably under 0.15-0.2s. 0.12 sits safely below the
# former and above the ~0.05s closure that triggered this fix, with margin on both sides.
MIN_PAUSE_WIDTH = 0.12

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
# af_nova's own histogram (2026-10-27, same literary_coral_biologist line1 passage, swept at
# floor speeds 0.46 and 0.40): a smooth, continuous spread of word-boundary noise from 0.03s
# up through ~0.38-0.39s, then one sharp jump straight to 0.52-0.57s for the voice's real
# punctuation pauses -- by far the largest jump anywhere in the sorted distribution (confirmed
# at two different speeds, so not a one-off). 0.45 sits cleanly in that gap.
GAP_THRESHOLD = {
    "af_heart": 0.30,  # raised 0.15->0.30, 2026-11-23: at 0.15, a genuine ~0.17-0.25s stop-closure
    # inside "apparent" (and a smaller 0.277s one inside "without") cleared the threshold and got
    # misread as a real comma-pause, splitting the word ("Ap... parent."). Verified directly:
    # re-running _detect_internal_gaps at 0.30 drops exactly those bad gaps and leaves every real
    # gap's duration on the test line unchanged. Confirmed clean by ear.
    "am_fenrir": 0.18,
    "af_nova": 0.45,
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
    "rattled": "rattuhled",  # af_nova: confirmed by ear 2026-11-04, "rattled" otherwise heard as "riled"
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
    "af_nova": {
        # Measured 2026-10-27 via the same iterative measure-correct loop, NATIVE_WPM=212.
        # 8 of 10 converged cleanly (<1% off); two wpm hit a REAL discontinuity, not ordinary
        # non-monotonic drift -- re-testing the same speed twice gave the same duration back
        # (so it's a stable cliff in the model's own chunking/pause behavior at that wpm, not
        # call-to-call jitter), and no amount of further proportional nudging closed the gap:
        # the search just bounced between two fixed duration clusters on either side of the
        # target. Both were resolved by manually probing speeds INSIDE the gap between the two
        # clusters (not extrapolating past the overshoot) and accepting the closer of two
        # tries, same practical-acceptance approach already used for af_heart/am_fenrir's own
        # problem wpm values -- these two are NOT yet tightened to <1% and may need another
        # pass later, exactly like af_heart's original 100/120 before its 2026-10-27 tightening.
        #   120wpm: clusters at speed~0.565->~33s and speed~0.590->~30.1s (target 31.50s).
        #     Best achieved: speed=0.573 -> 30.89s, -1.94% off.
        #   275wpm: clusters at speed~1.26->~15.46s and speed~1.41-1.42->~12.2s (target 13.75s)
        #     -- the SAME wpm value both af_heart and am_fenrir separately needed bracketed
        #     interpolation for, a consistent cross-voice trouble spot at this specific speed
        #     ratio, not a one-off. Best achieved: speed=1.326 -> 14.41s, +4.83% off (the other
        #     candidate, speed=1.35 -> 12.58s, was -8.48% off and clearly worse).
        # NOT yet by-ear confirmed on this content -- re-test by ear before treating as locked,
        # same discipline the Chirp3 HD pipeline and every other voice here already follows.
        100: 0.4676,  # -0.21%
        120: 0.573,   # -1.94% -- discontinuity, see note above
        140: 0.6744,  # +0.85%
        160: 0.7790,  # +0.61%
        180: 0.8130,  # -0.38%
        200: 0.9302,  # -0.53%
        225: 1.0981,  # +0.77%
        250: 1.2826,  # +0.60%
        275: 1.326,   # +4.83% -- discontinuity, see note above
        300: 1.3466,  # +0.24%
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


def _detect_lead_in_cut(wav_path: Path) -> float:
    """Finds where to cut off the sacrificial "Well," lead-in: the midpoint of the real pause
    right after "Well," -- NOT simply "the second silence gap ffmpeg finds" (see the real bug
    this replaced, below). The first gap is always just the natural pre-roll before "Well"
    itself starts speaking, not the boundary we want.

    d=0.02 (not 0.05) -- confirmed 2026-10-27: at 275/300wpm (speed >=~1.36), the real pause
    after "Well," is shorter than 0.05s and simply doesn't register as its own silence event
    at that threshold, so the old code silently grabbed the NEXT real gap instead -- a real
    comma pause well inside the actual sentence -- and cut there, chopping off "Well, Dr.
    Elena Castillo," entirely (caught by the user hearing playback start mid-sentence at "a
    marine biologist").

    REAL BUG FOUND AND FIXED 2026-10-28 (owl-build session, am_fenrir): the fix above used "the
    SECOND gap found" as the real post-"Well," pause, implicitly assuming exactly one pre-roll
    gap comes before it. Confirmed false on a real dictation line (60wpm, literary_snowy_owl_
    photographer line1): "Well" itself produced its own short internal micro-gaps (47ms, 26ms)
    BEFORE the real, longer post-comma pause (146ms), pushing the real pause to the FOURTH gap
    overall, not the second. Cutting at the naive "index 1" gap (0.3385s) landed inside "Well"
    itself, leaving it audibly half-spoken at the start of the real content -- caught by the
    user actually hearing the word "Well" in finished audio. (This is a separate, independent
    bug from the soft-point word-splitting issue reconciled the same day across the af_nova/
    af_bella/af_sky branches -- af_bella and af_sky have their OWN separate fixes to this same
    function for their own voices' different failure modes; this fix is for main/am_fenrir
    only, per that reconciliation -- see HANDOFF.md.)

    Fix: among every gap after the first (pre-roll), take the LARGEST one within a generous
    early window (1.5s after pre-roll ends -- "Well," should never legitimately take longer
    than this at any rate tested) as the real post-"Well," pause, rather than trusting a fixed
    index. Provably backward-compatible with the simple case (exactly one gap before the real
    pause): with only one candidate, "the largest" and "index 1" are the same gap. It still
    works at the fast end (275/300wpm) where the real pause is tiny, since it's still the
    largest nearby gap there even though "nearby" and "largest" are both small numbers in that
    regime -- verified against the original fast-speed fix's own data."""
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
    preroll_end = ends[0]
    window = 1.5
    candidates = [(s, e) for s, e in zip(starts[1:], ends[1:]) if s <= preroll_end + window]
    if not candidates:
        candidates = [(starts[1], ends[1])]  # fallback: old behavior, better than crashing

    # CONFIRMED BUG, 2026-11-16 (Claude Code, from Paola's by-ear report on literary_snowy_owl_
    # photographer's floor-rate samples): "pick the single largest candidate" breaks when TWO
    # candidates are close in size -- a micro-gap genuinely INSIDE "Well," (e.g. between its
    # onset consonant and vowel) can be marginally LARGER than the real trailing pause that
    # comes after it, so the old code confidently picked the wrong, earlier one. Confirmed on
    # line9 (am_fenrir, floor_rate=0.46): candidates (0.419-0.632, dur 0.213s) vs the real pause
    # at (1.451-1.650, dur 0.198s) -- a 93% tie, decided by 14ms. Cutting at the early one left
    # ~1.1s of "Well,"'s own tail (the back half of the word plus its trailing decay) audible
    # right before the real content -- exactly what Paola heard as an extra "well, it" leaking
    # into line9's start. Same signature found on line17 (0.063s vs a later 0.074s candidate,
    # an 85% tie) -- her "static"/garbled report on that line's early words ("trouble") is
    # consistent with the same leaked tail throwing off _estimate_clause_boundaries' uniform-
    # pace assumption for everything downstream, not a separate bug.
    # Fix: among candidates within TIE_RATIO of the largest, prefer the LATEST one -- a real
    # inter-word pause reliably comes after any micro-gap inside "Well," itself, never before
    # it, so when two candidates are close in size the later one is the safer bet. Checked
    # against every other flagged line (1, 7, 8, 22, 27) plus the original 2026-10-28 fix's own
    # case (micro-gaps at 18%/32% of the real pause) before picking 0.8 as the threshold -- none
    # of those have a second candidate within 80% of the max, so this only changes line9/line17's
    # outcome, nothing already working.
    TIE_RATIO = 0.8
    max_dur = max(e - s for s, e in candidates)
    tied = [(s, e) for s, e in candidates if (e - s) >= TIE_RATIO * max_dur]
    s_real, e_real = max(tied, key=lambda x: x[1])
    return (s_real + e_real) / 2


def synthesize_kokoro(text: str, voice: str, speed: float, out_path: Path, tmp_dir: Path, tag: str = "x"):
    """Synthesizes `text` at the given raw speed, with the lead-in glitch fix applied.
    Does NOT handle sub-floor speeds (below FLOOR_RATE) on its own -- see
    synthesize_kokoro_paused for that."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    untrimmed = tmp_dir / f"untrimmed_{tag}.wav"
    _run_node_synth(text, voice, speed, untrimmed)
    cut = _detect_lead_in_cut(untrimmed)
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


def _estimate_clause_boundaries(text: str, voice: str, floor_rate: float, tmp_dir: Path,
                                 hard_gaps: list, baseline_dur: float) -> list:
    """Estimates where every real clause boundary (comma/semicolon/colon/sentence-ending
    punctuation -- generator.py's own CLAUSE_BREAK_CHARS/split_into_natural_chunks) falls in
    TIME within the real continuous baseline recording. Each clause is synthesized as its OWN
    short, throwaway measurement-only call -- never concatenated, never used as real output
    audio, so this does not violate the standing rule against ever stitching separately-
    synthesized pieces together (see synthesize_kokoro_paused).

    CONFIRMED BUG, 2026-10-28 (af_nova, caught by a peer session's by-ear review): the first
    version of this function trusted the raw CUMULATIVE SUM of isolated-clause durations
    directly as the time estimate. That drifts severely and IMMEDIATELY, not just late in a
    long passage -- on the real test passage, the raw cumulative estimate had already
    overshot the recording's first real hard gap (13.94s) by the 3rd clause (16.59s estimated
    vs. the real passage already past its first period at 13.94s). That misplaced the local
    search windows for "biologist" and "picture" onto the wrong spot entirely, splitting both
    words -- not a tuning problem, a structurally wrong estimate.

    THE FIX: use the real hard_gaps (ground truth, measured directly in the actual continuous
    recording -- see _detect_internal_gaps) as anchor points, and only trust isolated-clause
    timing for the RELATIVE position of comma/semicolon/colon boundaries WITHIN each real,
    true segment between two anchors -- never as an absolute cumulative sum run freely from
    t=0. Sentence-ending (./!/?) boundaries are matched, in order, to the "internal" hard gaps
    (excluding the clip-ending trailing one, identified as whichever hard gap's own end sits
    within 1.5s of baseline_dur) -- confirmed on the real test passage: 3 internal sentence
    ends, 3 internal hard gaps, exact match, with the 4th hard gap correctly identified as
    trailing silence. If the counts don't match for a new passage/voice, there's no reliable
    anchor mapping -- fall back to the raw (drift-prone) estimate rather than guess a wrong
    one; _snap_soft_point's exclusion margin and local search are still a safety net, just a
    weaker one without this correction."""
    words = text.split()
    chunks, _ = gen.split_into_natural_chunks(words, len(words) + 1)  # pure punctuation breaks
    sentence_end_chars = set(".!?")

    raw_cum, is_sentence_end = [], []
    cumulative = 0.0
    for i, chunk in enumerate(chunks[:-1]):  # the last chunk's end is clip end, not a real boundary
        out_path = tmp_dir / f"boundary_est_{i}.wav"
        synthesize_kokoro(" ".join(chunk), voice, floor_rate, out_path, tmp_dir, tag=f"boundary_est_{i}")
        cumulative += ttsgen.get_duration_seconds(out_path)
        raw_cum.append(cumulative)
        last = chunk[-1].rstrip("\"')]")
        is_sentence_end.append(bool(last) and last[-1] in sentence_end_chars)

    internal_hard_mids = [(s + e) / 2 for s, e in sorted(hard_gaps) if baseline_dur - e > 1.5]
    sentence_end_indices = [i for i, f in enumerate(is_sentence_end) if f]

    if len(sentence_end_indices) != len(internal_hard_mids):
        return raw_cum  # no reliable anchor mapping -- see docstring; _snap_soft_point's own
        # width check (added 2026-11-15, see its docstring) is the real safety net now, not
        # this fallback choice -- do not re-narrow this without re-checking that fix first.

    anchor_raw = [0.0] + [raw_cum[i] for i in sentence_end_indices]
    anchor_real = [0.0] + internal_hard_mids

    corrected, seg = [], 0
    for est in raw_cum:
        while seg < len(anchor_raw) - 2 and est > anchor_raw[seg + 1]:
            seg += 1
        raw_lo, raw_hi = anchor_raw[seg], anchor_raw[seg + 1]
        real_lo, real_hi = anchor_real[seg], anchor_real[seg + 1]
        frac = (est - raw_lo) / (raw_hi - raw_lo) if raw_hi > raw_lo else 0.0
        corrected.append(real_lo + frac * (real_hi - real_lo))
    return corrected


def _snap_soft_point(wav_path: Path, estimated_time: float, hard_gaps: list,
                      window: float = 0.2, exclusion_margin: float = 0.3,
                      widen_window: float = 0.5):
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
    boundary should be nearby. Same technique, different (justified) scope.

    CONFIRMED BUG, 2026-10-28 (af_nova, "change" split reported at both 60/80wpm): this
    function's docstring always claimed it would skip a point with "no confirmable quiet
    moment nearby," but the code never actually checked that -- argmin over the window always
    returns SOME sample, even one that's solidly mid-word, if the true pause happens to fall
    just outside the +/-0.2s window. Confirmed directly on the real af_nova baseline: the true
    pause after "change," sat at ~17.33-17.41s (rms 4-30, genuine silence) while the narrow
    window here only reached 17.16s, so argmin picked the locally-quietest sample IN that
    window at t=17.15 -- rms~960, solidly voiced, splitting the word. THE FIX: gate the
    candidate against the file's own real silence floor (measured from its actual hard_gaps,
    so it's self-calibrating per recording/voice rather than an assumed absolute level); if
    the narrow-window candidate isn't real quiet, retry once with a wider window before giving
    up and returning None (matching the function's own stated -- previously unenforced --
    intent to skip rather than force)."""
    for s, e in hard_gaps:
        if abs(estimated_time - (s + e) / 2) < exclusion_margin:
            return None
    rms, times, sr, dur = _rms_envelope(wav_path)

    floor_samples = []
    for s, e in hard_gaps:
        gap_mask = (times >= s) & (times <= e)
        if gap_mask.any():
            floor_samples.append(float(rms[gap_mask].min()))
    silence_floor = float(np.median(floor_samples)) if floor_samples else 60.0
    quality_threshold = max(silence_floor * 10.0, 80.0)

    for w in (window, widen_window):
        lo, hi = max(0.0, estimated_time - w), min(dur, estimated_time + w)
        mask = (times >= lo) & (times <= hi)
        if not mask.any():
            continue
        idx = np.where(mask)[0]
        best = idx[np.argmin(rms[idx])]
        if rms[best] <= quality_threshold:
            # CONFIRMED BUG, 2026-11-15: being quiet enough isn't enough on its own --
            # confirmed directly on literary_snowy_owl_photographer line1/am_fenrir, a
            # single-sentence line whose commas each produce their own hard gap (so
            # _estimate_clause_boundaries' anchor-count check never matches and it falls back
            # to its raw, drift-prone estimate). That drift landed on a genuinely near-silent
            # dip -- but one only ~0.05s wide, right in the middle of "returned": a normal
            # voiceless-stop-consonant closure before "-turned", not a real clause pause.
            # Every real pause already measured in this project (hard gaps, af_nova's own
            # accepted soft points) runs at least ~0.19s wide; a plosive/stop closure is
            # reliably under 0.15-0.2s (the same ceiling this project's own 2026-10-28 bug
            # report used for the analogous hard-gap version of this problem). Measure how
            # wide the quiet region around `best` actually is and require it to clear
            # MIN_PAUSE_WIDTH before trusting it -- a real pause is comfortably wider; a
            # mid-word closure isn't. Cheap (reuses the already-computed rms/times arrays).
            left = best
            while left > 0 and rms[left - 1] <= quality_threshold:
                left -= 1
            right = best
            while right < len(rms) - 1 and rms[right + 1] <= quality_threshold:
                right += 1
            if times[right] - times[left] >= MIN_PAUSE_WIDTH:
                return float(times[best])
    return None


def _detect_soft_points(wav_path: Path, text: str, voice: str, floor_rate: float,
                         hard_gaps: list, baseline_dur: float, tmp_dir: Path,
                         exclusion_margin: float = 0.3) -> list:
    """Finds extra pause points at REAL clause boundaries the text itself implies, for voices
    (see SOFT_POINT_VOICES) whose real audible pauses (hard_gaps) are too few to absorb slow-
    wpm padding without each one dragging. Candidate locations come from
    _estimate_clause_boundaries (text-driven, hard-gap-anchored -- see its own docstring for
    the drift bug this fixes), each confirmed/corrected by _snap_soft_point (a narrow, text-
    justified local search) -- never from a blind signal-only search across the whole clip.
    A boundary already covered by a hard gap, or with no confirmable quiet moment nearby, is
    skipped rather than forced -- see SOFT_POINT_VOICES' comment for the earlier signal-only
    versions this replaces and why they broke on real content.

    CONFIRMED BUG, 2026-11-15: this is the real root cause of the "two 3.06s pauses on owl
    line1 @60wpm" item in kokoro-shared-bugs.md -- NOT the per-gap ceiling itself, which was
    already fixed (water-filling + cap is working correctly in _stretch_gaps_weighted). Direct
    trace of this exact line confirmed two soft points estimated >0.3s from their nearest hard
    gap (so _snap_soft_point's own pre-snap exclusion check passed) then had their local
    RMS-argmin search drag them to within 0.13s and 0.015s of that hard gap's own midpoint --
    the snap target and the hard gap are effectively the SAME quiet moment in the recording.
    Each point still obeys its own per-point cap individually, but two independently-capped
    insertions landing almost on top of each other in time produce ONE combined pause close to
    DOUBLE the cap, which is exactly what silencedetect reported. Fixed by re-checking the
    SNAPPED (not just the pre-snap estimated) position against every hard gap and every
    already-accepted soft point, and dropping it if still inside `exclusion_margin` -- cheap
    and safe since a dropped point just means one fewer (now-redundant) insertion point, not a
    missing one."""
    soft_points = []
    for t in _estimate_clause_boundaries(text, voice, floor_rate, tmp_dir, hard_gaps, baseline_dur):
        snapped = _snap_soft_point(wav_path, t, hard_gaps, exclusion_margin=exclusion_margin)
        if snapped is None:
            continue
        if any(abs(snapped - (s + e) / 2) < exclusion_margin for s, e in hard_gaps):
            continue
        if any(abs(snapped - p) < exclusion_margin for p in soft_points):
            continue
        soft_points.append(snapped)
    return soft_points


def _stretch_gaps(wav_path: Path, gaps: list, padding_needed: float, baseline_dur: float,
                   out_path: Path, tmp_dir: Path, max_pause: float = KOKORO_COMFORTABLE_GAP):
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
    gaps only.

    SECOND CONFIRMED BUG, 2026-10-29 (coordinator session, found while investigating a user
    report of 3-4s pauses on af_sky -- that turned out to live in the separate
    _stretch_gaps_proportional function, but checking this shared equal-split path for the
    same class of problem found it here too): equal-split had no ceiling either. Confirmed on
    af_bella's own already-by-ear-approved 60wpm clip: several gaps landed at 2.4-3.4s because
    her passage only has a handful of real gaps to absorb all the needed padding. Fixed with
    the SAME cap + water-filling + even-overflow-spread pattern _stretch_gaps_weighted already
    uses for af_nova/am_fenrir (reusing KOKORO_COMFORTABLE_GAP, not inventing a new number):
    every non-trailing gap's TOTAL length (natural + extra) is capped at `max_pause` via
    water-filling -- gaps that would exceed it under equal sharing are clamped there, and the
    padding they didn't take is redistributed evenly among the still-open gaps, repeated until
    stable. If total demand still exceeds capacity even with every gap at the cap (a real
    text/speed constraint, not a bug -- see _stretch_gaps_weighted's own comment on this), the
    unavoidable leftover spreads evenly across every non-trailing gap instead of concentrating
    on one. THIS CHANGES af_heart's and af_bella's already-approved 60/80wpm output wherever
    their own uncapped padding happened to exceed max_pause per gap -- treat both as needing a
    fresh by-ear pass, don't carry over the old approval."""
    trailing_idx = next((i for i, (s, e) in enumerate(gaps) if baseline_dur - e <= 1.5), None)
    naturals = {i: e - s for i, (s, e) in enumerate(gaps)}
    extras = {trailing_idx: 0.0} if trailing_idx is not None else {}

    remaining = padding_needed
    while True:
        open_idxs = [i for i in range(len(gaps)) if i not in extras]
        if not open_idxs:
            break
        share = remaining / len(open_idxs)
        newly_capped = False
        for i in open_idxs:
            if naturals[i] + share > max_pause:
                extras[i] = max(0.0, max_pause - naturals[i])
                remaining -= extras[i]
                newly_capped = True
        if not newly_capped:
            for i in open_idxs:
                extras[i] = share
            remaining = 0.0
            break

    if remaining > 1e-6:
        non_trailing = [i for i in range(len(gaps)) if i != trailing_idx]
        if non_trailing:
            share = remaining / len(non_trailing)
            for i in non_trailing:
                extras[i] = extras.get(i, 0.0) + share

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

    sequence = []
    for i, seg in enumerate(segments):
        sequence.append(seg)
        if i < len(segments) - 1:
            extra = extras.get(i, 0.0)
            if extra <= 1e-6:
                continue
            extra_wav = tmp_dir / f"extra_gap_{i}.wav"
            ttsgen.generate_silence_wav(extra, extra_wav)
            sequence.append(extra_wav)
    ttsgen.concat_wav(sequence, out_path)


def _stretch_gaps_weighted(wav_path: Path, hard_gaps: list, soft_points: list, padding_needed: float,
                            out_path: Path, baseline_dur: float, soft_to_hard_ratio: float = 0.4,
                            max_pause: float = KOKORO_COMFORTABLE_GAP, fade_ms: float = 15.0):
    """Same idea as _stretch_gaps (insert extra silence at existing gap midpoints, touching
    nothing else), but for voices with too few real gaps to absorb the needed padding without
    each one dragging (see SOFT_POINT_VOICES). Each hard gap's BASE share of the total padding
    scales PROPORTIONALLY to its own natural (pre-stretch) duration -- a gap that was already
    twice as long as another gets twice the extra time too -- which preserves the voice's own
    natural relative pause "shape" instead of flattening every real pause to the same length.
    Each soft point (see _detect_soft_points) gets a flat base share equal to
    `soft_to_hard_ratio` times the MEAN hard-gap share. A soft point isn't already silence, so
    a short fade in/out (fade_ms) is applied right at the cut to avoid an audible click -- hard
    gaps need no fade, they're already near-silent there.

    TWO fixes on top of that base proportional scheme, both confirmed by ear 2026-10-28
    (af_nova), after the first proportional version produced ~8s of silence after the last
    word at 60wpm and ~4s at 80wpm, plus ~4-6s internal pauses after "years."/"words.":

    1. The TRAILING gap (clip-ending silence after the last word, identified the same way
       _estimate_clause_boundaries does: whichever hard gap's own end sits within 1.5s of
       baseline_dur) gets ZERO extra padding, full stop. It was naturally the LARGEST of the
       four real gaps for af_nova purely because it's dead air after the recording ends, not
       a meaningful pause -- proportional weighting handed it the single biggest share of all
       padding for exactly that reason, which is backwards: stretching dead air after the
       content is over teaches nothing and reads as the recording being broken. It stays at
       its natural, Kokoro-produced length.
    2. Every remaining point (internal hard gaps + soft points) is capped at `max_pause`
       seconds TOTAL (natural + extra) via water-filling: whichever points would exceed the
       cap under plain proportional sharing get clamped to it, and the padding that would have
       gone to them is redistributed among the still-uncapped points, repeated until stable.
       This keeps the voice's natural relative emphasis where it fits under the cap, without
       letting any single real pause balloon into an obvious, dragging stop just because it
       started out as the largest natural gap. Default cap reuses KOKORO_COMFORTABLE_GAP
       (1.5s), the project's existing "comfortable pause" constant, rather than inventing a
       new number -- override per-voice if a different value is ever confirmed better."""
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    arr = np.frombuffer(raw, dtype=np.int16).copy()

    trailing_idx = next((i for i, (s, e) in enumerate(hard_gaps) if baseline_dur - e <= 1.5), None)

    points = []
    for i, (s, e) in enumerate(hard_gaps):
        natural = e - s
        is_trailing = (i == trailing_idx)
        points.append({"t": (s + e) / 2, "natural": natural, "weight": natural,
                        "is_soft": False, "is_trailing": is_trailing,
                        "extra": 0.0 if is_trailing else None})
    hard_naturals = [p["natural"] for p in points if not p["is_trailing"]]
    mean_hard = sum(hard_naturals) / len(hard_naturals) if hard_naturals else 0.0
    soft_weight = soft_to_hard_ratio * mean_hard
    for t in soft_points:
        points.append({"t": t, "natural": 0.0, "weight": soft_weight, "is_soft": True,
                        "is_trailing": False, "extra": None})

    remaining = padding_needed - sum(p["extra"] for p in points if p["extra"] is not None)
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

    # The passage can have fewer real insertion points than a very slow wpm target needs to
    # stay under `max_pause` everywhere -- confirmed 2026-10-28, af_nova: 60wpm needs the
    # 36.25s baseline to reach 63s (+74%) through only 10 non-trailing points, which hit the
    # 1.5s cap at just 12.42s of total capacity, leaving 14.33s with nowhere to go. Rather
    # than silently drop it (undershooting the real wpm target) or dump it all on whichever
    # point happens to be weighted highest, spread the unavoidable excess EVENLY (flat, not
    # proportional) across every non-trailing point -- past this point every point is already
    # past "comfortable," so fairness matters more than preserving relative shape. The
    # trailing gap still gets none of it.
    if remaining > 1e-6:
        non_trailing = [p for p in points if not p["is_trailing"]]
        if non_trailing:
            share = remaining / len(non_trailing)
            for p in non_trailing:
                p["extra"] += share

    cuts = [(p["t"], p["extra"], p["is_soft"]) for p in points]
    cuts.sort(key=lambda x: x[0])

    fade_n = int(fade_ms / 1000 * sr)
    segments, silences = [], []
    prev_sample = 0
    for t, extra, is_soft in cuts:
        cut_sample = int(t * sr)
        seg = arr[prev_sample:cut_sample].astype(np.float64)
        if is_soft and fade_n > 0 and len(seg) > fade_n:
            seg[-fade_n:] *= np.linspace(1, 0, fade_n)
        segments.append(seg)
        prev_sample = cut_sample
        silences.append(extra)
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
        soft_points = _detect_soft_points(baseline_path, text, voice, floor_rate, gaps, baseline_dur, tmp_dir)
        print(f"[kokoro_pacing] {len(gaps)} real pauses + {len(soft_points)} text-anchored soft "
              f"points, {padding_needed:.2f}s to distribute (proportionally weighted)")
        ratio = SOFT_TO_HARD_RATIO.get(voice, 0.4)
        _stretch_gaps_weighted(baseline_path, gaps, soft_points, padding_needed, stretched_path,
                               baseline_dur, soft_to_hard_ratio=ratio)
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
    # stretched further. Trim it down to MAX_TRAILING_SILENCE if it's longer than that --
    # this is the one place output duration is allowed to land UNDER target_duration, since
    # cutting pure post-content silence doesn't change how the actual speech was paced.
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
