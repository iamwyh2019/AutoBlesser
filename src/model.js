import { pipeline } from '@huggingface/transformers';

let classifier = null;
let device = null;

export async function loadModel(onProgress) {
  const useWebGPU = 'gpu' in navigator;
  device = useWebGPU ? 'webgpu' : 'wasm';
  classifier = await pipeline(
    'audio-classification',
    'onnx-community/ast-finetuned-audioset-10-10-0.4593-ONNX',
    {
      dtype: useWebGPU ? 'fp32' : 'q8',
      device: useWebGPU ? 'webgpu' : 'wasm',
      progress_callback: onProgress,
    },
  );
}

export async function classify(audioFloat32Array) {
  const results = await classifier(audioFloat32Array, {
    topk: 10,
    sampling_rate: 16000,
  });
  return results; // [{ label, score }, ...]
}

export function isModelLoaded() {
  return classifier !== null;
}

export function getDevice() {
  return device;
}
