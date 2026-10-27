// Direct ONNX call, bypassing kokoro-js's high-level wrapper entirely -- same technique
// StenoPace uses (raw onnxruntime-node + phonemizer), to test whether the cold-start glitch
// is specific to the kokoro-js wrapper's own call setup, or lives in the model itself.
// NOTE: the public onnx-community model only outputs `waveform` (no per-token `durations`,
// unlike StenoPace's own custom "kokoro-timestamped" export) -- so this does NOT give us
// precise word-span timing. That's fine for this test: we only need clean audio.
import ort from "onnxruntime-node";
import { phonemize } from "phonemizer";
import fs from "node:fs";
import { execSync } from "node:child_process";

const MODEL = "node_modules/@huggingface/transformers/.cache/onnx-community/Kokoro-82M-v1.0-ONNX/onnx/model_quantized.onnx";
const VOCAB = JSON.parse(fs.readFileSync("node_modules/@huggingface/transformers/.cache/onnx-community/Kokoro-82M-v1.0-ONNX/tokenizer.json", "utf8")).model.vocab;
const VOICE_BIN = "node_modules/kokoro-js/voices/af_heart.bin";
const STYLE_SIZE = 256;
const SAMPLE_RATE = 24000;

function pushChars(ids, text) {
  for (const ch of text) if (VOCAB[ch] !== undefined) ids.push(VOCAB[ch]);
}

async function main() {
  const text = process.argv[2];
  const speed = parseFloat(process.argv[3]);
  const outPath = process.argv[4];

  const session = await ort.InferenceSession.create(MODEL, { executionProviders: ["cpu"] });

  const phonemes = (await phonemize(text, "en-us")).join(" ");
  const ids = [0];
  pushChars(ids, phonemes);
  ids.push(0);

  const voiceBuf = fs.readFileSync(VOICE_BIN);
  const voiceData = new Float32Array(voiceBuf.buffer, voiceBuf.byteOffset, voiceBuf.length / 4);
  const offset = STYLE_SIZE * Math.min(Math.max(ids.length - 2, 0), 509);
  const style = voiceData.slice(offset, offset + STYLE_SIZE);

  const feeds = {
    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids.map((id) => BigInt(id))), [1, ids.length]),
    style: new ort.Tensor("float32", style, [1, STYLE_SIZE]),
    speed: new ort.Tensor("float32", Float32Array.from([speed]), [1]),
  };

  const t0 = Date.now();
  const out = await session.run(feeds);
  console.log(`Synthesis: ${((Date.now() - t0) / 1000).toFixed(2)}s`);

  const pcm = out.waveform.data;
  // Write a minimal 32-bit float WAV (same format kokoro-js produces internally).
  const header = Buffer.alloc(44);
  header.write("RIFF", 0); header.writeUInt32LE(36 + pcm.length * 4, 4); header.write("WAVE", 8);
  header.write("fmt ", 12); header.writeUInt32LE(16, 16); header.writeUInt16LE(3, 20); // 3 = IEEE float
  header.writeUInt16LE(1, 22); header.writeUInt32LE(SAMPLE_RATE, 24); header.writeUInt32LE(SAMPLE_RATE * 4, 28);
  header.writeUInt16LE(4, 32); header.writeUInt16LE(32, 34);
  header.write("data", 36); header.writeUInt32LE(pcm.length * 4, 40);
  fs.writeFileSync(outPath, Buffer.concat([header, Buffer.from(pcm.buffer, pcm.byteOffset, pcm.length * 4)]));
  console.log(`Saved ${pcm.length / SAMPLE_RATE}s of audio -> ${outPath}`);
}

main();
