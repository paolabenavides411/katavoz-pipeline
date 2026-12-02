#!/usr/bin/env python3
"""Kokoro voice calibration diagnostic battery -- companion tool to
handoff/voice-calibration-runbook.md. Written 2026-11-05 (Claude Code) after the af_bella
80wpm seeding bug (a plausible-looking formula silently reproduced an already-failed speed
instead of using a real measurement that was already available) made clear this project needed
a standing, reusable way to CHECK a voice's behavior before committing to a calibration number,
not just react once something sounds wrong.

Free and local (Kokoro has no per-call cost) -- run this as many times as needed, repeat any
stage a few times before trusting a single result (Kokoro's own synthesis has confirmed
run-to-run jitter, see kokoro-shared-bugs.md item -5).

Usage:
  python3 diagnose_voice.py --voice af_heart --stage native
  python3 diagnose_voice.py --voice am_fenrir --stage floor --candidates 0.60,0.55,0.50,0.46,0.42,0.40
  python3 diagnose_voice.py --voice am_fenrir --stage gapthreshold --floor 0.46
  python3 diagnose_voice.py --voice am_fenrir --stage softpoints --floor 0.46 --gap-threshold 0.18
  python3 diagnose_voice.py --voice af_bella --stage leadin --floor 0.55 --lines "Yes." "No, sir."
  python3 diagnose_voice.py --voice af_bella --stage determinism --speed 1.4311 --text "No, sir." --reps 6
  python3 diagnose_voice.py --voice af_heart --stage all   (runs native + gapthreshold + softpoints
                                                              + leadin + determinism against the
                                                              standard test passage; floor rate
                                                              must still be given or by-ear-
                                                              confirmed separately -- this script
                                                              cannot judge "clean" for you)

Every stage prints a plain-language verdict and, where the runbook has a matching row, names it
directly so the next step is obvious.
"""
import argparse
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
import kokoro_pacing as kp  # noqa: E402

# Reuses the Whisper-timestamp lead-in cut machinery proven this session (build_direct.py /
# build_qa_floor.py) rather than reimplementing it -- these are prototype files, but the
# TECHNIQUE is validated and this is a diagnostic tool, not production synthesis code.
PROTOTYPE_DIR = Path("/Users/flaca/Documents/katavoz copy/artifacts/pacing-prototype-2026-11-02")
sys.path.insert(0, str(PROTOTYPE_DIR))
import build_direct as BD  # noqa: E402

DEFAULT_PASSAGE = (
    "Dr. Elena Castillo, a marine biologist, had spent eleven years, diving the same stretch "
    "of reef, though she never grew tired of it. The coral here told a story only she could "
    "measure, and she worked patiently, cataloging each healthy colony before the tide turned."
)
TMP = Path("/tmp/diagnose_voice")
TMP.mkdir(exist_ok=True)


def stage_native(voice, text, out_dir):
    out = out_dir / "native_speed1.wav"
    kp._run_node_synth(text, voice, 1.0, out)
    cut = kp._detect_lead_in_cut(out)
    trimmed = out_dir / "native_trimmed.wav"
    subprocess.run([kp.ttsgen.FFMPEG_BIN, "-y", "-i", str(out), "-ss", str(cut), str(trimmed)],
                   capture_output=True, text=True)
    dur = kp.ttsgen.get_duration_seconds(trimmed)
    n = kp.gen.spoken_word_count(text)
    wpm = n / dur * 60
    print(f"\n=== native pace ({voice}, speed=1.0) ===")
    print(f"  {n} words, {dur:.2f}s -> {wpm:.1f} wpm")
    print(f"  Suggested NATIVE_WPM[\"{voice}\"] = {round(wpm)}")
    print(f"  (Saved: {trimmed})")
    return wpm


def stage_floor(voice, text, candidates, out_dir):
    print(f"\n=== floor-rate candidates ({voice}) ===")
    print("This script can only synthesize candidates and measure their wpm -- 'clean' is a "
          "by-ear judgment, never automated. Send ALL of these for review; the runbook says "
          "pick the SLOWEST one that still sounds clean, not just 'a good one.'")
    n = kp.gen.spoken_word_count(text)
    for speed in candidates:
        out = out_dir / f"floor_candidate_{speed:.2f}.wav"
        kp._run_node_synth(text, voice, speed, out)
        cut = kp._detect_lead_in_cut(out)
        trimmed = out_dir / f"floor_candidate_{speed:.2f}_trim.wav"
        subprocess.run([kp.ttsgen.FFMPEG_BIN, "-y", "-i", str(out), "-ss", str(cut), str(trimmed)],
                       capture_output=True, text=True)
        dur = kp.ttsgen.get_duration_seconds(trimmed)
        wpm = n / dur * 60
        print(f"  speed={speed:.2f}: {dur:.2f}s -> {wpm:.1f} wpm  ({trimmed})")


def stage_gapthreshold(voice, text, floor_rate, out_dir):
    print(f"\n=== gap-threshold histogram ({voice} @ speed={floor_rate}) ===")
    baseline = out_dir / "gapthresh_baseline.wav"
    kp._run_node_synth(text, voice, floor_rate, baseline)
    cut = kp._detect_lead_in_cut(baseline)
    trimmed = out_dir / "gapthresh_trimmed.wav"
    subprocess.run([kp.ttsgen.FFMPEG_BIN, "-y", "-i", str(baseline), "-ss", str(cut), str(trimmed)],
                   capture_output=True, text=True)
    # sweep at a low d to catch everything, including word-boundary noise -- we want the FULL
    # distribution so we can find the real break, not pre-filter it away.
    result = subprocess.run(
        [kp.ttsgen.FFMPEG_BIN, "-i", str(trimmed), "-af", "silencedetect=noise=-30dB:d=0.03", "-f", "null", "-"],
        capture_output=True, text=True)
    starts, ends = [], []
    for line in result.stderr.splitlines():
        if "silence_start:" in line:
            starts.append(float(line.split("silence_start:")[1].strip()))
        elif "silence_end:" in line:
            ends.append(float(line.split("silence_end:")[1].split("|")[0].strip()))
    durations = sorted(e - s for s, e in zip(starts, ends) if s > 0.05)
    if len(durations) < 2:
        print(f"  Only {len(durations)} gap(s) found at all -- not enough data for a histogram. "
              f"This voice may need a lower sweep threshold or this passage has too few pauses.")
        return None
    print(f"  {len(durations)} candidate gaps found, sorted (seconds):")
    print("  " + ", ".join(f"{d:.3f}" for d in durations))
    jumps = [(durations[i + 1] - durations[i], i) for i in range(len(durations) - 1)]
    biggest_jump, idx = max(jumps)
    suggested = (durations[idx] + durations[idx + 1]) / 2
    print(f"  Largest jump in the sorted list: {durations[idx]:.3f}s -> {durations[idx+1]:.3f}s "
          f"(gap of {biggest_jump:.3f}s)")
    print(f"  Suggested GAP_THRESHOLD[\"{voice}\"] = {suggested:.2f}")
    print(f"  Runbook row: 'A word gets split/clipped mid-word after padding' -- re-derive this "
          f"per voice, never reuse another voice's value.")
    return suggested


def stage_softpoints(voice, text, floor_rate, gap_threshold, out_dir):
    print(f"\n=== soft-point / sparse-pause need check ({voice} @ speed={floor_rate}, "
          f"threshold={gap_threshold}) ===")
    baseline = out_dir / "softpt_baseline.wav"
    kp._run_node_synth(text, voice, floor_rate, baseline)
    cut = kp._detect_lead_in_cut(baseline)
    trimmed = out_dir / "softpt_trimmed.wav"
    subprocess.run([kp.ttsgen.FFMPEG_BIN, "-y", "-i", str(baseline), "-ss", str(cut), str(trimmed)],
                   capture_output=True, text=True)
    gaps = kp._detect_internal_gaps(trimmed, threshold=gap_threshold)
    print(f"  {len(gaps)} real gap(s) found at this threshold.")
    if len(gaps) < 8:
        print(f"  SPARSE (<8) -- this voice likely needs text-driven soft-point padding for "
              f"60/80wpm (add to SOFT_POINT_VOICES), or 60/80wpm padding will produce too few, "
              f"too-long pauses. Runbook row: 'One or two pauses balloon to 3+ seconds.'")
    else:
        print(f"  Comfortable (>=8) -- soft points probably not needed, but confirm by ear once "
              f"real 60/80wpm padding is built.")
    return gaps


def _group_lead_in(chunks, contig_gap=0.08):
    group = [chunks[0]]
    i = 1
    while i < len(chunks):
        if chunks[i]["timestamp"][0] - group[-1]["timestamp"][1] <= contig_gap:
            group.append(chunks[i]); i += 1
        else:
            break
    return group, i


def stage_leadin(voice, speed, lines, out_dir, reps=3):
    print(f"\n=== lead-in-cut reliability ({voice} @ speed={speed}, {reps} reps/line) ===")
    print("Runbook principle: a single sample is not reliable evidence on either engine -- "
          "repeat before concluding a line is safe or broken.")
    any_bad = False
    for li, text in enumerate(lines):
        results = []
        for rep in range(reps):
            tag = f"leadin_{li}_{rep}"
            untrimmed = out_dir / f"{tag}.wav"
            kp._run_node_synth(text, voice, speed, untrimmed)
            chunks = BD.word_ts_batch({tag: untrimmed})[tag]
            group, idx = _group_lead_in(chunks)
            lead_end = group[-1]["timestamp"][1]
            next_start = chunks[idx]["timestamp"][0] if idx < len(chunks) else lead_end + 0.3
            cut = max(lead_end, next_start - 0.03)
            cut_path = out_dir / f"{tag}_cut.wav"
            subprocess.run([kp.ttsgen.FFMPEG_BIN, "-y", "-i", str(untrimmed), "-ss", f"{cut:.3f}", str(cut_path)],
                           capture_output=True, text=True)
            verify_chunks = BD.word_ts_batch({f"{tag}_v": cut_path})[f"{tag}_v"]
            heard = " ".join(c["text"].strip() for c in verify_chunks)
            norm = lambda t: t.strip().rstrip(".?!,").lower()
            ok = norm(heard) == norm(text)
            results.append(ok)
            if not ok:
                any_bad = True
                print(f"  [{li}] rep{rep}: MISMATCH  EXPECTED={text!r}  HEARD={heard!r}")
        clean = sum(results)
        print(f"  [{li}] \"{text}\": {clean}/{reps} clean" + ("" if clean == reps else "  <-- UNRELIABLE"))
    if any_bad:
        print("  Runbook rows to check: 'the lead-in word survives', 'real leading word(s) get "
              "eaten', 'the lead-in word ends up fused', or 'Whisper hears the lead-in as TWO "
              "chunks' -- match the specific HEARD text above to the closest row.")
    else:
        print("  All lines clean across all reps at this speed.")
    return any_bad


def stage_determinism(voice, text, speed, out_dir, reps=6):
    print(f"\n=== determinism check ({voice} @ speed={speed}, text={text!r}, {reps} reps) ===")
    durations = []
    transcripts = []
    for rep in range(reps):
        tag = f"det_{rep}"
        out = out_dir / f"{tag}.wav"
        kp._run_node_synth(text, voice, speed, out)
        dur = kp.ttsgen.get_duration_seconds(out)
        durations.append(dur)
        chunks = BD.word_ts_batch({tag: out})[tag]
        transcripts.append(" ".join(c["text"].strip() for c in chunks))
    unique_durs = len(set(round(d, 2) for d in durations))
    unique_transcripts = len(set(transcripts))
    print(f"  durations: {[round(d,2) for d in durations]}")
    print(f"  {unique_durs} distinct duration value(s), {unique_transcripts} distinct transcript(s) "
          f"across {reps} reps")
    if unique_durs > 1 or unique_transcripts > 1:
        print("  NOT deterministic for this input -- a single sample is not reliable evidence; "
              "always test a handful of times before concluding safe/broken (runbook item -5).")
    else:
        print("  Fully reproducible across these reps (still not a guarantee for other inputs).")
    return durations, transcripts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voice", required=True)
    p.add_argument("--stage", default="all",
                   choices=["native", "floor", "gapthreshold", "softpoints", "leadin", "determinism", "all"])
    p.add_argument("--text", default=DEFAULT_PASSAGE)
    p.add_argument("--candidates", default="0.60,0.55,0.50,0.46,0.42,0.40")
    p.add_argument("--floor", type=float, default=None)
    p.add_argument("--gap-threshold", type=float, default=None)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--lines", nargs="*", default=["Yes.", "No, sir.", "Were you working at the warehouse?"])
    p.add_argument("--reps", type=int, default=None)
    p.add_argument("--out-dir", default=str(TMP))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    voice = args.voice

    if args.stage in ("native", "all"):
        stage_native(voice, args.text, out_dir)
    if args.stage == "floor":
        candidates = [float(x) for x in args.candidates.split(",")]
        stage_floor(voice, args.text, candidates, out_dir)
    if args.stage in ("gapthreshold", "all"):
        if args.floor is None:
            print("\n(skipping gapthreshold/softpoints/leadin -- pass --floor once it's by-ear confirmed)")
        else:
            threshold = stage_gapthreshold(voice, args.text, args.floor, out_dir)
            gt = args.gap_threshold or threshold
            if args.stage == "all" and gt:
                stage_softpoints(voice, args.text, args.floor, gt, out_dir)
                stage_leadin(voice, args.floor, args.lines, out_dir, reps=args.reps or 3)
                stage_determinism(voice, args.lines[0], args.floor, out_dir, reps=args.reps or 6)
    elif args.stage == "softpoints":
        if args.floor is None or args.gap_threshold is None:
            print("softpoints needs --floor and --gap-threshold")
        else:
            stage_softpoints(voice, args.text, args.floor, args.gap_threshold, out_dir)
    elif args.stage == "leadin":
        stage_leadin(voice, args.speed, args.lines, out_dir, reps=args.reps or 3)
    elif args.stage == "determinism":
        stage_determinism(voice, args.text, args.speed, out_dir, reps=args.reps or 6)


if __name__ == "__main__":
    main()
