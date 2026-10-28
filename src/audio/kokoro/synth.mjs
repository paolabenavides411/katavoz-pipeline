// Minimal CLI wrapper around kokoro-js: given text/voice/speed, write one WAV file.
// Called from Python (same pattern as the existing generator.py's ffmpeg subprocess calls) --
// all pacing/chunking/trimming logic stays in Python, this does synthesis only.
//
// Usage: node synth.mjs <voice> <speed> <outPath> < text-on-stdin
//
// A short "Well," is always prepended to the real text before synthesis and never removed
// here -- the model's first-token prediction is measurably unstable (a real, reproducible
// glitch, confirmed by ear on 2026-10-26, worse at slower speeds), so every call sacrifices
// a throwaway lead-in word instead of risking the glitch landing on real content. The caller
// trims it off afterward using silence detection (see kokoro_pacing.py's trim_lead_in) --
// not done here, since finding the right cut point needs the same ffmpeg tooling already
// used everywhere else in this project, not a second, separate implementation in JS.

import { KokoroTTS } from "kokoro-js";

const [voice, speedArg, outPath] = process.argv.slice(2);
if (!voice || !speedArg || !outPath) {
  console.error("Usage: node synth.mjs <voice> <speed> <outPath>  (text comes from stdin)");
  process.exit(1);
}
const speed = parseFloat(speedArg);

let text = "";
process.stdin.setEncoding("utf8");
for await (const chunk of process.stdin) text += chunk;
text = text.trim();
if (!text) {
  console.error("No text provided on stdin.");
  process.exit(1);
}

// Per-voice override: af_bella runs "Well," straight into the real sentence with no
// detectable pause at any speed above ~0.58 (confirmed 2026-10-27 via RMS-envelope
// inspection -- the comma-based lead-in's "second silence gap" was landing either inside
// "Well" itself or mid-word in the real content, depending on speed). A lead-in ending in
// a hard sentence-final period ("This is a test.") reliably produces a genuine pause before
// the real text starts, confirmed across the voice's actual calibration speed range
// (0.58-1.6). Every other voice keeps the original "Well, " lead-in untouched -- this was
// never an issue for af_heart/am_fenrir, don't change what already works for them.
const LEAD_IN_BY_VOICE = {
  af_bella: "Testing. ",
};
const LEAD_IN = LEAD_IN_BY_VOICE[voice] || "Well, ";

let tts;
try {
  tts = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", {
    dtype: "q8",
    device: "cpu",
  });
} catch (err) {
  console.error(`MODEL_LOAD_FAILED: ${err.message}`);
  process.exit(1);
}

try {
  const audio = await tts.generate(LEAD_IN + text, { voice, speed });
  await audio.save(outPath);
  console.log("OK");
} catch (err) {
  console.error(`SYNTH_FAILED: ${err.message}`);
  process.exit(1);
}
