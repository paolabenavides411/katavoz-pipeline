#!/usr/bin/env python3
"""Chirp3 HD (Google Cloud TTS) voice calibration diagnostic -- companion tool to
handoff/voice-calibration-runbook.md. Written 2026-11-05 (Claude Code), same session as
diagnose_voice.py's Kokoro equivalent.

Chirp3 HD costs real money per synthesis call, so unlike diagnose_voice.py this tool is
FREE/STATIC-ONLY by default -- it checks structure (VOICE_PROFILES, transcript punctuation
density, candidate pacing-fix phrases) without making any TTS call. The one stage that DOES
cost money (forced-cut prediction) is `check_narration_pacing.py`, already built and billed
per call -- this script prints the exact command to run it rather than invoking it silently,
so a real spend is always a deliberate, visible decision, same discipline as everywhere else
in this project (CLAUDE.md: "Always generate and confirm ONE small sample... diagnose audio
problems objectively").

Usage:
  python3 diagnose_chirp3.py --voice achernar --stage gradient
  python3 diagnose_chirp3.py --voice achernar --stage punctuation --transcript drafts/<key>/transcript.json
  python3 diagnose_chirp3.py --stage parenthetical --phrase "however,"
  python3 diagnose_chirp3.py --voice achernar --stage all --transcript drafts/<key>/transcript.json
"""
import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
import generator as gen  # noqa: E402


def stage_gradient(voice):
    print(f"\n=== flat-rate-across-speed risk check ({voice}) ===")
    profile = gen.VOICE_PROFILES.get(voice)
    if not profile:
        print(f"  '{voice}' not found in VOICE_PROFILES. Known voices: "
              f"{', '.join(gen.VOICE_PROFILES.keys())}")
        return
    rates = profile.get("rate_by_wpm", {})
    window = {wpm: rates.get(wpm) for wpm in (140, 160, 180) if wpm in rates}
    print(f"  rate_by_wpm[140/160/180] = {window}")
    values = [v for v in window.values() if v is not None]
    flat = len(set(values)) == 1 if values else False
    overrides = profile.get("continuous_rate_overrides", {})
    print(f"  continuous_rate_overrides = {overrides or '(none)'}")
    if flat and not overrides:
        print("  FLAT across 140-180 with NO continuous-narration override -- this is itself a "
              "risk factor (confirmed on Achernar: a flat rate=1.0 table forced 15/31 lines into "
              "severe mid-word cuts at 140wpm continuous narration, fixed only after finding "
              "Charon's table had a real gradient Achernar's lacked). Runbook row: 'A voice "
              "sounds right for short QA lines but wrong for continuous narration.' Before this "
              "voice is used for Literary/Jury Charge content, run the per-line forced-cut "
              "predictor (see --stage pacing-check below) rather than assuming it's fine.")
    elif flat and overrides:
        print("  Flat QA table, but a continuous_rate_overrides entry already exists -- check "
              "it was actually derived from real per-line forced-cut testing, not guessed.")
    else:
        print("  Has a real per-speed gradient (like Charon's) -- lower risk, but still confirm "
              "with the forced-cut predictor before trusting it for continuous narration.")


def _unbroken_stretch_lengths(text):
    words = text.split()
    run = 0
    runs = []
    for w in words:
        run += 1
        if w.rstrip('"\')]')[-1:] in gen.CLAUSE_BREAK_CHARS:
            runs.append(run)
            run = 0
    if run:
        runs.append(run)
    return runs


def stage_punctuation(transcript_path):
    print(f"\n=== long-unbroken-stretch scan ({transcript_path}) ===")
    data = json.loads(Path(transcript_path).read_text())
    lines = data if isinstance(data, list) else data.get("lines", data.get("transcript", []))
    flagged = []
    for entry in lines:
        text = entry["text"] if isinstance(entry, dict) else entry
        runs = _unbroken_stretch_lengths(text)
        worst = max(runs) if runs else len(text.split())
        if worst >= 16:
            num = entry.get("line_num") if isinstance(entry, dict) else None
            flagged.append((num, worst, text))
    if not flagged:
        print("  No stretch of 16+ words without internal punctuation found. Low risk for "
              "erratic/inconsistent pause placement.")
    else:
        print(f"  {len(flagged)} line(s) with a 16+ word unbroken stretch -- the engine has to "
              f"improvise where to breathe here, and different calls can choose differently. "
              f"Runbook row: 'A long sentence produces inconsistent pause placement between "
              f"different generation runs.' Consider a punctuation/rewrite pass before "
              f"generating the full speed ladder:")
        for num, worst, text in flagged:
            label = f"line {num}" if num is not None else "line"
            print(f"    {label} ({worst} words unbroken): {text[:80]}")


def stage_parenthetical(phrase):
    print(f"\n=== single-word-parenthetical check: {phrase!r} ===")
    words = phrase.split()
    chunks, _ = gen.split_into_natural_chunks(words, len(words) + 1)
    single_word_chunks = [c for c in chunks if len(c) == 1]
    if single_word_chunks:
        print(f"  {len(single_word_chunks)} single-word chunk(s) found: "
              f"{[' '.join(c) for c in single_word_chunks]}")
        print("  NEVER use a single-word comma-wrapped parenthetical as a pacing fix -- it "
              "will synthesize with zero surrounding context and sound unnatural in isolation. "
              "Use a 2+ word phrase, or restructure the sentence instead.")
    else:
        print(f"  No single-word chunks -- chunks: {[' '.join(c) for c in chunks]}")
        print("  Safe from this specific failure mode.")


def stage_pacing_check_reminder(voice):
    print(f"\n=== forced-cut pacing check (COSTS REAL MONEY -- not run automatically) ===")
    print("  This script never calls check_narration_pacing.py itself. To actually predict "
          "forced mid-word cuts before spending on full audio generation, run:")
    print(f"    python3 check_narration_pacing.py --transcript <path> --witness-voice {voice} "
          f"--wpm 140,160 --continuous")
    print("  Re-run any line with a thin (1-pause) safety margin 2-3 times -- that margin has "
          "confirmed call-to-call jitter and can flip from 'safe' to 'at risk'.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voice", default=None)
    p.add_argument("--stage", default="all",
                   choices=["gradient", "punctuation", "parenthetical", "pacing-check", "all"])
    p.add_argument("--transcript", default=None)
    p.add_argument("--phrase", default="however,")
    args = p.parse_args()

    if args.stage in ("gradient", "all"):
        if args.voice:
            stage_gradient(args.voice)
        else:
            print("\n(skipping gradient check -- pass --voice)")
    if args.stage in ("punctuation", "all"):
        if args.transcript:
            stage_punctuation(args.transcript)
        else:
            print("\n(skipping punctuation scan -- pass --transcript)")
    if args.stage in ("parenthetical", "all"):
        stage_parenthetical(args.phrase)
    if args.stage in ("pacing-check", "all"):
        stage_pacing_check_reminder(args.voice or "<voice>")


if __name__ == "__main__":
    main()
