import * as tf from '@tensorflow/tfjs';

async function loadClassMap() {
  const resp = await fetch('/yamnet_class_map.csv');
  const text = await resp.text();
  const lines = text.trim().split('\n').slice(1); // skip header
  const classNames = [];
  let sneezeIndex = -1;

  for (const rawLine of lines) {
    const line = rawLine.replace(/\r/g, '');
    // CSV format: index,mid,display_name (display_name may be quoted)
    const match = line.match(/^(\d+),([^,]+),(.+)$/);
    if (!match) continue;
    const idx = parseInt(match[1], 10);
    const name = match[3].replace(/^"|"$/g, '');
    classNames[idx] = name;
    if (name === 'Sneeze') sneezeIndex = idx;
  }

  console.log(`Parsed ${classNames.filter(Boolean).length} classes from CSV (${lines.length} lines)`);
  if (sneezeIndex === -1) {
    console.log('First 3 raw lines:', lines.slice(0, 3));
    console.log('Sample names found:', classNames.slice(40, 50));
    throw new Error('Sneeze class not found in class map CSV');
  }

  return { classNames, sneezeIndex };
}

export async function loadYAMNet(onProgress) {
  onProgress('Loading class map...');
  const { classNames, sneezeIndex } = await loadClassMap();

  onProgress('Loading YAMNet model (~14MB)...');
  const model = await tf.loadGraphModel('/yamnet/model.json');

  onProgress('Warming up model...');
  console.log('Model input shape:', model.inputs.map((i) => i.shape));
  console.log('Model output shape:', model.outputs.map((o) => o.shape));

  // Warm up — try predict first, fall back to executeAsync
  let useExecuteAsync = false;
  const warmupInput = tf.zeros([15600]);
  try {
    const result = model.predict(warmupInput);
    if (Array.isArray(result)) {
      result.forEach((t) => t.dispose());
    } else {
      result.dispose();
    }
  } catch {
    // predict failed (dynamic ops), use executeAsync
    useExecuteAsync = true;
    try {
      const result = await model.executeAsync(warmupInput);
      if (Array.isArray(result)) {
        result.forEach((t) => t.dispose());
      } else {
        result.dispose();
      }
    } catch (e2) {
      warmupInput.dispose();
      throw new Error('Model warmup failed: ' + e2.message);
    }
  }
  warmupInput.dispose();

  console.log('YAMNet loaded. useExecuteAsync:', useExecuteAsync);
  console.log('Sneeze class index:', sneezeIndex);

  return { model, classNames, sneezeIndex, useExecuteAsync };
}

export async function classify(model, useExecuteAsync, audioSamples) {
  const input = tf.tensor1d(audioSamples);
  let outputs;
  try {
    if (useExecuteAsync) {
      outputs = await model.executeAsync(input);
    } else {
      outputs = model.predict(input);
    }
  } catch (e) {
    input.dispose();
    throw e;
  }

  // YAMNet outputs [scores, embeddings, spectrogram]
  // scores shape: [N, 521] where N is number of time frames
  let scores;
  try {
    const scoreTensor = Array.isArray(outputs) ? outputs[0] : outputs;
    // Aggregate across time frames — take max per class
    const aggregated = scoreTensor.shape.length > 1
      ? scoreTensor.max(0)
      : scoreTensor;
    scores = aggregated.dataSync();
    if (aggregated !== scoreTensor) aggregated.dispose();
  } finally {
    if (Array.isArray(outputs)) {
      outputs.forEach((t) => t.dispose());
    } else {
      outputs.dispose();
    }
    input.dispose();
  }

  return scores;
}

export function disposeModel(model) {
  if (model) model.dispose();
}
