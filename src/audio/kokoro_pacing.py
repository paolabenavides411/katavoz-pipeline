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

NATIVE_WPM = {"af_heart": 179, "am_fenrir": 205}  # measured natural pace per voice, same role as
# generator.py's NATIVE_WPM

# The slowest raw speed that still sounds clean per voice -- confirmed by ear, voice-specific
# (af_heart 2026-10-26: 0.5 clean, 0.4 glitchy/staticky; am_fenrir 2026-10-27: 0.5 clean, 0.46
# clean, 0.45 has mild glitches on specific words (biologist/patiently/healthy), 0.42/0.4
# confirmed glitchy -- narrowed by ear to the slowest still-clean value per voice, same
# methodology both times, never assumed to transfer from one voice to another).
FLOOR_RATE = {"af_heart": 0.5, "am_fenrir": 0.46}

# generator.py's default COMFORTABLE_GAP (0.65s) was tuned for Chirp3 HD, whose floor rate
# sits proportionally much closer to its slowest target speeds than Kokoro's does here
# (confirmed 2026-10-27: FLOOR_RATE=0.5 is ~90wpm for af_heart, a ~30wpm/50% gap over a
# 60wpm target -- on a real 4-sentence passage this needed 31 pause points against only ~8
# real punctuation breaks, forcing 26 tiny 2-3 word chunks and audibly choppy results).
# Fewer, longer pauses fit the actual gap better than forcing that many short chunks.
KOKORO_COMFORTABLE_GAP = 1.5

# Internal-gap silence-detection threshold (seconds), per voice -- confirmed 2026-10-27 this
# is NOT safely reusable across voices. af_heart's real comma/period pauses cleanly separate
# from word-boundary noise above 0.15s. am_fenrir's voice produces audible plosive stop-
# closures (confirmed on "picture", "reef"/"cannot") that land at 0.150-0.159s, indistinguishable
# from his real pauses at af_heart's threshold -- one landed INSIDE "picture" and got stretched,
# audibly splitting the word in two. Re-measuring fenrir's own gap-duration histogram found a
# clean break at 0.17-0.22s (stable across that whole range, not a knife-edge value); 0.18 used.
# Always re-derive from the real histogram for any future voice, never assume 0.15 transfers.
GAP_THRESHOLD = {"af_heart": 0.15, "am_fenrir": 0.18}

# Voices where the padding needed at 60/80wpm can't be comfortably absorbed by real
# comma/period pauses alone. Confirmed 2026-10-27: am_fenrir's voice only produces 6 real
# natural pauses in the literary_coral_biologist line1 test passage (vs af_heart's 14 in the
# SAME text -- a real voice-prosody difference, not a detection gap: a dB-threshold sweep
# found no hidden extra real pauses at any sensitivity). Splitting ~26s of 60wpm padding across
# just 6 points stretched each to 3-5s, confirmed by ear as an obvious, dragging pause. The fix:
# find additional "soft" insertion points at the quietest moment inside each long unpunctuated
# stretch (not real silence, just locally quiet -- a short fade in/out avoids an audible click)
# and give them less weight than the real punctuation pauses, so the real pauses still read as
# more significant than the soft ones. See _detect_soft_points/synthesize_kokoro_paused.
SOFT_POINT_VOICES = {"am_fenrir"}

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

    REAL BUG FOUND AND FIXED 2026-10-28: the original fix above used "the SECOND gap found"
    as the real post-"Well," pause, implicitly assuming exactly one pre-roll gap comes before
    it. Confirmed false on a real dictation line (am_fenrir, 60wpm, literary_snowy_owl_
    photographer line1): "Well" itself produced its own short internal micro-gaps (47ms,
    26ms -- plausibly the brief stop-closure in the "W" glide or similar) BEFORE the real,
    longer post-comma pause (146ms), pushing the real pause to the FOURTH gap overall, not the
    second. Cutting at the naive "index 1" gap (0.3385s) landed inside "Well" itself, leaving
    it audibly half-spoken at the start of the real content -- caught by the user actually
    hearing the word "Well" in finished audio.

    Fix: among every gap after the first (pre-roll), take the LARGEST one within a generous
    early window (1.5s after pre-roll ends -- "Well," should never legitimately take longer
    than this at any rate tested) as the real post-"Well," pause, rather than trusting a fixed
    index. This still works at the fast end (275/300wpm) where the real pause is tiny, since
    it's still the largest nearby gap there even though "nearby" and "largest" are both small
    numbers in that regime -- verified against the original fast-speed fix's own data."""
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
    s_real, e_real = max(candidates, key=lambda x: x[1] - x[0])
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
    """Short-time RMS energy envelope of a mono 16-bit WAV, used by _detect_soft_points to
    find the quietest moment inside a long unpunctuated stretch (not full silence -- just
    locally quiet relative to its neighbors)."""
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


def _detect_soft_points(wav_path: Path, hard_gaps: list, text: str, target_spacing: float = 2.6,
                         edge_margin: float = 0.35, start_margin: float = 0.5,
                         min_window: float = 2.2, boundary_margin_frac: float = 0.25) -> list:
    """Finds extra "soft" insertion points inside the long stretches BETWEEN hard gaps, for
    voices (see SOFT_POINT_VOICES) whose real comma/period pauses are too few to absorb the
    padding a slow wpm target needs without each one dragging.

    REAL BUG FOUND AND FIXED 2026-10-28: the original version scanned each whole sub-window
    for the single globally quietest RMS instant, with no notion of where word BOUNDARIES
    actually are. Confirmed by ear on literary_snowy_owl_photographer line1: this reliably
    finds the stop-consonant closure INSIDE a word (its most literal silence) rather than a
    gap BETWEEN words, since a plosive/affricate closure (the "t" in "re-turn-ed", the "ch" in
    "Churchill") is often quieter than any real inter-word gap in a clean continuous reading --
    audibly splitting the word in two once that point got stretched. Same underlying class of
    problem as the earlier "picture" hard-gap false-positive (see GAP_THRESHOLD's comment),
    just for soft points instead of silencedetect.

    Fix: use the known word count and the clip's own total duration to estimate roughly where
    each INTER-word boundary falls (assuming roughly uniform pacing -- an approximation, but
    one that keeps the search away from word interiors), then only look for the locally
    quietest RMS instant within a small window (`boundary_margin_frac` of one estimated
    word-duration) around each candidate boundary inside the sub-window, never across the
    whole sub-window. This can't perfectly rule out a false positive (timing estimates drift
    for real speech), but it structurally can't land deep inside a single word's interior the
    way the old whole-window scan could.

    `start_margin` keeps the very first ~0.5s of the clip off-limits (can still carry leftover
    pre-roll residue from the lead-in cut, not a real word-boundary signal)."""
    rms, times, sr, dur = _rms_envelope(wav_path)
    n_words = len(text.split())
    words_per_sec = n_words / dur if dur > 0 else 0

    edges = [0.0]
    for s, e in hard_gaps:
        edges.append(s)
        edges.append(e)
    edges.append(dur)
    windows = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)]

    soft_points = []
    if words_per_sec <= 0:
        return soft_points
    margin = boundary_margin_frac / words_per_sec
    for a, b in windows:
        if b - a < min_window:
            continue
        lo, hi = max(a + edge_margin, start_margin), b - edge_margin
        if hi <= lo:
            continue
        n_sub = max(1, round((hi - lo) / target_spacing))
        sub_edges = np.linspace(lo, hi, n_sub + 1)
        for i in range(n_sub):
            slo, shi = sub_edges[i], sub_edges[i + 1]
            k_lo = max(1, int(slo * words_per_sec))
            k_hi = int(shi * words_per_sec) + 1
            candidates = []
            for k in range(k_lo, k_hi):
                t_est = k / words_per_sec
                if not (slo <= t_est <= shi):
                    continue
                mask = (times >= t_est - margin) & (times <= t_est + margin)
                if not mask.any():
                    continue
                idx = np.where(mask)[0]
                best_local = idx[np.argmin(rms[idx])]
                candidates.append((float(rms[best_local]), float(times[best_local])))
            if not candidates:
                continue
            candidates.sort(key=lambda x: x[0])
            soft_points.append(candidates[0][1])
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


def _stretch_gaps_weighted(wav_path: Path, hard_gaps: list, soft_points: list, padding_needed: float,
                            out_path: Path, hard_weight: float = 1.0, soft_weight: float = 0.35,
                            fade_ms: float = 15.0):
    """Same idea as _stretch_gaps (insert extra silence at existing gap midpoints, touching
    nothing else), but for voices with too few real gaps to absorb the needed padding without
    each one dragging (see SOFT_POINT_VOICES). Real comma/period gaps (hard_gaps) get a full
    share of the padding; the extra soft points found by _detect_soft_points get a smaller
    share each (soft_weight < 1.0) so they read as light breathing room, not as equally
    significant pauses. A soft point isn't already silence, so a short fade in/out (fade_ms)
    is applied right at the cut to avoid an audible click -- hard gaps need no fade, they're
    already near-silent there.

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

    cuts = [((s + e) / 2, hard_weight, False) for s, e in hard_gaps]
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
    already chose to pause on its own (plus, for SOFT_POINT_VOICES, a few extra points at its
    quietest moments -- see _detect_soft_points)."""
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
        soft_points = _detect_soft_points(baseline_path, gaps, text)
        print(f"[kokoro_pacing] {len(gaps)} real pauses + {len(soft_points)} soft points, "
              f"{padding_needed:.2f}s to distribute (weighted)")
        _stretch_gaps_weighted(baseline_path, gaps, soft_points, padding_needed, stretched_path)
    else:
        print(f"[kokoro_pacing] {len(gaps)} natural internal pauses found, "
              f"{padding_needed:.2f}s to distribute among them")
        extra_per_gap = padding_needed / len(gaps)
        _stretch_gaps(baseline_path, gaps, extra_per_gap, stretched_path, tmp_dir)

    final_dur = ttsgen.get_duration_seconds(stretched_path)
    print(f"[kokoro_pacing] stretched: {final_dur:.2f}s (target {target_duration:.2f}s)")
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
