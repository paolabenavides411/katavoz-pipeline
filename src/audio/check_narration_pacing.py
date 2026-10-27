#!/usr/bin/env python3
"""Pre-flight pacing checker for single-narrator (Literary/Jury Charge)
transcripts -- predicts, WITHOUT generating full audio and without anyone
listening, which lines will get an arbitrary mid-word forced pause when
read at a given wpm.

Root cause (confirmed 2026-10-09 on literary_coral_biologist): at a wpm
below the voice's natural pace, the continuous baseline reading usually
finishes short of the target duration, so build_adaptive_chunks() has to
insert `desired_pauses = round(padding_needed / COMFORTABLE_GAP)` pause
points. If the line's real punctuation (commas/periods/etc) doesn't supply
that many break points, the algorithm force-subdivides the LONGEST
remaining unpunctuated segment at its word-count midpoint, repeatedly --
landing on an arbitrary word boundary rather than a grammatical one. This
script replicates that exact decision (importing the real
build_adaptive_chunks / split_into_natural_chunks, not a reimplementation)
to flag which lines will do this and exactly where the forced cut lands,
before spending any audio-generation budget or anyone's listening time.

Usage:
  python3 src/audio/check_narration_pacing.py --transcript drafts/<key>/transcript.json \
      --witness-voice achernar --wpm 140,160 [--continuous]

Costs one real TTS call per (line, wpm) checked -- a baseline reading, same
as synthesize_paused's own first step. Cheap (a few cents for a full
31-line dictation at 2 speeds), but real money, so this is a deliberate
check, not a free static-only analysis.
"""
import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR.parent.parent / "tts_project"))

import generator as gen  # noqa: E402
import tts_generate as ttsgen  # noqa: E402


def check_line(entry, wpm, voice_name, rate, api_key, tmp_dir):
    text = entry["text"]
    words = text.split()
    n = gen.spoken_word_count(text)
    target = n / wpm * 60

    raw_bytes = gen.synthesize_resilient(text, voice_name, rate, api_key)
    raw_mp3 = tmp_dir / "baseline_raw.mp3"
    raw_mp3.write_bytes(raw_bytes)
    trimmed = tmp_dir / "baseline_trim.wav"
    gen.wav_trim_silence(raw_mp3, trimmed)
    normalized = gen.normalize_internal_gaps(trimmed, tmp_dir, tag="baseline")
    baseline_dur = ttsgen.get_duration_seconds(normalized)

    if baseline_dur >= target:
        return {"line_num": entry["line_num"], "wpm": wpm, "status": "safe",
                "reason": "baseline already meets target, no chunking", "baseline_dur": round(baseline_dur, 2),
                "target": round(target, 2)}

    padding = target - baseline_dur
    desired_pauses = max(1, round(padding / gen.COMFORTABLE_GAP))
    natural_chunks, _ = gen.split_into_natural_chunks(words, max_chunk_words=len(words) + 1)
    natural_breaks = len(natural_chunks) - 1

    if natural_breaks >= desired_pauses:
        return {"line_num": entry["line_num"], "wpm": wpm, "status": "safe",
                "reason": f"chunking needed ({desired_pauses} pauses) but natural punctuation already supplies {natural_breaks}",
                "baseline_dur": round(baseline_dur, 2), "target": round(target, 2)}

    # Replicate build_adaptive_chunks' forced-subdivision exactly to find
    # where the arbitrary cut(s) will land.
    chunks = [list(c) for c in natural_chunks]
    extra_needed = desired_pauses - natural_breaks
    forced_cuts = []
    min_piece = 2
    for _ in range(extra_needed):
        best_idx, best_len = -1, min_piece * 2 - 1
        for i, c in enumerate(chunks):
            if len(c) > best_len:
                best_idx, best_len = i, len(c)
        if best_idx == -1:
            break
        c = chunks[best_idx]
        mid = max(min_piece, min(len(c) - min_piece, len(c) // 2))
        before, after = c[:mid], c[mid:]
        forced_cuts.append((before[-1], after[0], " ".join(c)))
        chunks[best_idx:best_idx + 1] = [before, after]

    return {
        "line_num": entry["line_num"], "wpm": wpm, "status": "at_risk",
        "reason": f"needs {desired_pauses} pauses, only {natural_breaks} real punctuation breaks -- {extra_needed} forced cut(s)",
        "baseline_dur": round(baseline_dur, 2), "target": round(target, 2),
        "forced_cuts": [f'"{b}" | "{a}"  (inside: "{seg}")' for b, a, seg in forced_cuts],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--witness-voice", default="achernar", choices=sorted(gen.VOICE_PROFILES))
    parser.add_argument("--wpm", default="140,160")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--lines", default=None, help="Comma-separated line_num subset, default all")
    parser.add_argument("--override-rate", type=float, default=None,
                         help="Test an experimental rate instead of the voice's configured table value (does not modify generator.py)")
    args = parser.parse_args()

    api_key = ttsgen.get_api_key()
    gen.set_voice_pair("achird", args.witness_voice)
    voice_name = gen.VOICE_PROFILES[args.witness_voice]["voice_id"]
    wpms = [int(w) for w in args.wpm.split(",")]
    data = json.load(open(args.transcript))
    if args.lines:
        wanted = {int(x) for x in args.lines.split(",")}
        data = [e for e in data if e["line_num"] in wanted]

    tmp_dir = gen.TMP_DIR / "_pacing_check"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for wpm in wpms:
        if args.override_rate is not None:
            rate = args.override_rate
        else:
            rate = gen.fixed_rate_for("witness", wpm, continuous=args.continuous) if wpm <= 225 else wpm / gen.NATIVE_WPM["witness"]
        print(f"\n[{wpm}wpm, rate={rate:.3f}]")
        for entry in data:
            r = check_line(entry, wpm, voice_name, rate, api_key, tmp_dir)
            results.append(r)
            tag = "AT RISK" if r["status"] == "at_risk" else "safe"
            print(f"  line{entry['line_num']:02d}: {tag:7s} -- {r['reason']}")
            if r["status"] == "at_risk":
                for cut in r["forced_cuts"]:
                    print(f"             forced cut: {cut}")

    at_risk = [r for r in results if r["status"] == "at_risk"]
    print(f"\n{len(at_risk)} at-risk (line, wpm) combination(s) out of {len(results)} checked")
    json.dump(results, open(tmp_dir / "results.json", "w"), indent=2)
    print(f"Full results: {tmp_dir / 'results.json'}")


if __name__ == "__main__":
    main()
