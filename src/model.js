import { pipeline } from '@huggingface/transformers';

let classifier = null;
let device = null;

const CANDIDATE_LABELS = [
  'a person sneezing',
  'a sneeze sound',
  'someone sneezing loudly',
  'coughing',
  'clapping hands',
  'a person speaking',
  'background noise',
  'music playing',
];

const SNEEZE_LABELS = new Set([
  'a person sneezing',
  'a sneeze sound',
  'someone sneezing loudly',
]);

export function isSneezeLabel(label) {
  return SNEEZE_LABELS.has(label);
}

export async function loadModel(onProgress) {
  const useWebGPU = 'gpu' in navigator;
  device = useWebGPU ? 'webgpu' : 'wasm';

  const opts = {
    device: useWebGPU ? 'webgpu' : 'wasm',
    progress_callback: onProgress,
  };

  try {
    opts.dtype = 'q8';
    classifier = await pipeline(
      'zero-shot-audio-classification',
      'Xenova/clap-htsat-unfused',
      opts,
    );
  } catch {
    // q8 not available — fall back to fp32
    opts.dtype = 'fp32';
    classifier = await pipeline(
      'zero-shot-audio-classification',
      'Xenova/clap-htsat-unfused',
      opts,
    );
  }

  // Warmup with 1s of silence to cache text embeddings
  const warmup = new Float32Array(16000);
  await classifier(warmup, CANDIDATE_LABELS);
}

export async function classify(audioFloat32Array) {
  const results = await classifier(audioFloat32Array, CANDIDATE_LABELS);
  return results; // [{ label, score }, ...]
}

export function isModelLoaded() {
  return classifier !== null;
}

export function getDevice() {
  return device;
}
