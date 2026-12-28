// The note model (Basic Pitch, Spotify, Apache 2.0: vendor/basic-pitch.onnx) on ONNX Runtime Web.
// A worker of its own, which notes-worker.js ends once the song is heard: nothing else gives back
// the memory the model takes, over 100 MB.
//   notes-worker → { input, count }  so many windows of samples
//   ←            { note, onset }  what the model hears in them, or { error }
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.bundle.min.mjs";
import { WINDOW } from "./notes.js";

ort.env.wasm.wasmPaths = { wasm: "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm" };
ort.env.wasm.numThreads = 1;

async function load() {
  const model = new Uint8Array(await (await fetch(new URL("../vendor/basic-pitch.onnx", import.meta.url))).arrayBuffer());
  return ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
}
const session = load(); // at once, while the page readies the samples
session.catch(() => {}); // told with the first answer

onmessage = async ({ data: { input, count } }) => {
  try {
    const out = await (await session).run({ "serving_default_input_2:0": new ort.Tensor("float32", input, [count, WINDOW, 1]) });
    postMessage({ note: out["StatefulPartitionedCall:1"].data, onset: out["StatefulPartitionedCall:2"].data });
  } catch (error) {
    postMessage({ error: String(error?.message ?? error) });
  }
};
