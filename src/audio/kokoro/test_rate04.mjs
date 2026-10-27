import { KokoroTTS } from "kokoro-js";
const TEXT = "Well, Dr. Elena Castillo, a marine biologist, has dived the same stretch of reef off the coast for the better part of eleven years. She has watched it change, and the change, even now, is hard for her to put into words. Someone who has never seen a healthy reef cannot really picture it. They could never fully understand what has been lost.";
const tts = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", { dtype: "q8", device: "cpu" });
const audio = await tts.generate(TEXT, { voice: "af_heart", speed: 0.4 });
await audio.save("/tmp/rate04_untrimmed.wav");
console.log("done");
