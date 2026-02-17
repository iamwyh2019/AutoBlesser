# Sneeze Blesser — Implementation Spec

A browser-based app that listens to the microphone, detects sneezes using the YAMNet ML model, and responds with "Bless you!" via speech synthesis.

## Architecture Overview

```
Mic → AudioContext (16kHz) → Ring Buffer (continuous)
                           ↘
                    RMS Volume Monitor (every 50ms, cheap)
                           ↓
                    Volume spike? ──No──→ do nothing
                           ↓ Yes
                    Snapshot ring buffer (last 0.96s)
                           ↓
                    Compute mel spectrogram
                           ↓
                    YAMNet inference → sneeze probability
                           ↓
                    Above threshold? ──No──→ ignore
                           ↓ Yes
                    Speak "Bless you!" + cooldown 3s
```

Two-stage detection: Stage 1 is a near-zero-cost volume check running continuously. Stage 2 (YAMNet) only runs when something loud happens — maybe a few times per minute in a typical room.

## Tech Stack

- **Vite + React** (scaffolded with `npm create vite@latest`)
- **TensorFlow.js** (`@tensorflow/tfjs`) for model loading and tensor ops
- **Web Audio API** for mic capture, resampling, and volume monitoring
- **Web Speech API** (`speechSynthesis`) for "Bless you!" output
- **Tailwind CSS** (optional, or plain CSS — keep it simple)

Install:
```bash
npm install @tensorflow/tfjs
```

No other ML dependencies needed. Everything runs client-side.

---

## Detailed Implementation

### 1. Audio Capture

**Goal:** Capture mono 16kHz PCM audio continuously into a ring buffer.

```javascript
const audioCtx = new AudioContext({ sampleRate: 16000 });
```

**CRITICAL — Browser compatibility for `sampleRate: 16000`:**
- Chrome 55+: ✅ supported
- Firefox 61+: ✅ supported
- Safari 14.1+: ✅ supported
- If this fails, fall back to native sample rate + manual downsampling (see Fallback Resampling below)

**Audio pipeline setup:**
```
getUserMedia({ audio: true })
  → createMediaStreamSource(stream)
  → connect to ScriptProcessorNode (for raw PCM capture)
  → also connect to AnalyserNode (for cheap volume monitoring)
```

**Use ScriptProcessorNode for PCM capture** (deprecated but universally supported and simpler than AudioWorklet for this use case):
```javascript
const processor = audioCtx.createScriptProcessor(4096, 1, 1);
processor.onaudioprocess = (e) => {
  const samples = e.inputBuffer.getChannelData(0); // Float32Array
  ringBuffer.write(samples);
};
source.connect(processor);
processor.connect(audioCtx.destination); // Required for ScriptProcessor to work — won't produce sound since input-only
```

**⚠️ ScriptProcessorNode gotcha:** It MUST be connected to `audioCtx.destination` to receive events, even though we're not playing audio. This won't produce sound because the input is mic data, not a generated signal. If you skip this connection, `onaudioprocess` never fires.

**AudioWorklet alternative** (better performance, more complex setup):
If ScriptProcessorNode causes issues, use AudioWorklet. This requires:
1. A separate JS file for the worklet processor
2. `audioCtx.audioWorklet.addModule('processor.js')`
3. Message passing via ports
Only do this if ScriptProcessorNode proves problematic.

### 2. Ring Buffer

**Goal:** Continuously store the last ~2 seconds of audio so when a volume spike is detected, we already have the audio that *caused* the spike (including its onset).

```javascript
class RingBuffer {
  constructor(capacity) {
    this.buffer = new Float32Array(capacity); // e.g., 32000 = 2s at 16kHz
    this.writePos = 0;
    this.filled = false; // Tracks if buffer has been fully written at least once
  }

  write(samples) {
    for (let i = 0; i < samples.length; i++) {
      this.buffer[this.writePos] = samples[i];
      this.writePos = (this.writePos + 1) % this.buffer.length;
      if (this.writePos === 0) this.filled = true;
    }
  }

  // Returns the last `length` samples in chronological order
  readLast(length) {
    const out = new Float32Array(length);
    let readPos = (this.writePos - length + this.buffer.length) % this.buffer.length;
    for (let i = 0; i < length; i++) {
      out[i] = this.buffer[readPos];
      readPos = (readPos + 1) % this.buffer.length;
    }
    return out;
  }
}
```

**Size:** 32,000 samples = 2 seconds at 16kHz. We only need 15,360 (0.96s) for YAMNet, but extra headroom lets us grab audio slightly after the spike too.

### 3. Volume Pre-Filter (Stage 1)

**Goal:** Cheaply detect "something loud happened" ~20 times/sec.

Use the AnalyserNode (runs on audio thread, zero main-thread cost for the FFT):
```javascript
const analyser = audioCtx.createAnalyser();
analyser.fftSize = 2048;
source.connect(analyser);

const dataArray = new Float32Array(analyser.fftSize);

function checkVolume() {
  analyser.getFloatTimeDomainData(dataArray);
  let sum = 0;
  for (let i = 0; i < dataArray.length; i++) {
    sum += dataArray[i] * dataArray[i];
  }
  const rms = Math.sqrt(sum / dataArray.length);
  return rms;
}
```

**Thresholding strategy:**
- Don't use a fixed threshold — ambient noise varies wildly
- Instead, track a **running average** of RMS over the last ~5 seconds
- Trigger when current RMS > `average * SPIKE_MULTIPLIER` (start with 3–5x)
- Also require an absolute minimum RMS (e.g., 0.05) to avoid triggering in dead silence from tiny fluctuations
- This makes it adaptive to different environments

```javascript
// Pseudocode
const SPIKE_MULTIPLIER = 4;
const MIN_ABSOLUTE_RMS = 0.05;
const AVERAGE_WINDOW = 100; // ~5s at 20 checks/sec

let rmsHistory = [];

function isSpike(currentRMS) {
  rmsHistory.push(currentRMS);
  if (rmsHistory.length > AVERAGE_WINDOW) rmsHistory.shift();
  const avg = rmsHistory.reduce((a, b) => a + b, 0) / rmsHistory.length;
  return currentRMS > Math.max(avg * SPIKE_MULTIPLIER, MIN_ABSOLUTE_RMS);
}
```

**Polling rate:** Use `setInterval(checkAndMaybeClassify, 50)` — 20 checks/sec. Don't use `requestAnimationFrame` because it pauses when the tab is backgrounded (and someone might sneeze while the tab is in the background).

### 4. Mel Spectrogram Computation

**This is the hardest part. Getting this wrong means the model outputs garbage.**

YAMNet expects a specific mel spectrogram. The parameters are non-negotiable:

| Parameter | Value | Notes |
|-----------|-------|-------|
| Sample rate | 16,000 Hz | Must match exactly |
| STFT window | 400 samples (25ms) | Hann window |
| STFT hop | 160 samples (10ms) | |
| FFT size | 512 | Next power of 2 above 400 |
| Mel bands | 64 | |
| Mel min freq | 125.0 Hz | |
| Mel max freq | 7,500.0 Hz | |
| Log offset | 0.001 | `log(mel + 0.001)` |
| Patch frames | 96 | 0.96 seconds |

**Implementation steps:**

#### 4a. Framing and Windowing
Take 15,360 samples (0.96s), split into overlapping frames:
- Frame length: 400 samples
- Hop: 160 samples
- Number of frames: `floor((15360 - 400) / 160) + 1 = 94` ... actually:
  - `(15360 - 400) / 160 = 93.5` → 94 frames? Need to check.
  - YAMNet expects exactly 96 frames. This means it actually uses `96 * 160 + 400 - 160 = 15,600` samples (0.975s). **Pad the 15,360 samples to 15,600 with zeros at the end**, or capture 15,600 samples instead.

**⚠️ CRITICAL: Sample count for exactly 96 frames:**
```
num_samples = (96 - 1) * 160 + 400 = 15,600
```
So grab 15,600 samples from the ring buffer, NOT 15,360. If less is available, zero-pad.

Apply a Hann window to each frame:
```javascript
function hannWindow(length) {
  const window = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    window[i] = 0.5 * (1 - Math.cos(2 * Math.PI * i / length));
  }
  return window;
}
```

#### 4b. FFT
Use TF.js for the FFT — it has `tf.spectral.rfft`:
```javascript
// frames: tf.Tensor2D [96, 400] (windowed)
// Pad each frame to 512 for FFT
const padded = frames.pad([[0, 0], [0, 112]]); // 400 → 512
const stft = tf.spectral.rfft(padded); // [96, 257] complex
const magnitudes = stft.abs(); // [96, 257]
const powerSpectrum = magnitudes.square(); // [96, 257]
```

#### 4c. Mel Filterbank
Create a mel filterbank matrix of shape `[257, 64]` that maps FFT bins to mel bands.

**Mel scale conversion:**
```javascript
function hzToMel(hz) { return 2595 * Math.log10(1 + hz / 700); }
function melToHz(mel) { return 700 * (10 ** (mel / 2595) - 1); }
```

**Build the filterbank matrix:**
```javascript
function createMelFilterbank(numFFTBins, numMelBins, sampleRate, melMin, melMax) {
  const fftBinWidth = sampleRate / (2 * (numFFTBins - 1)); // ~31.25 Hz per bin
  const melLow = hzToMel(melMin);
  const melHigh = hzToMel(melMax);
  const melPoints = new Float32Array(numMelBins + 2);
  for (let i = 0; i < numMelBins + 2; i++) {
    melPoints[i] = melToHz(melLow + (melHigh - melLow) * i / (numMelBins + 1));
  }

  // Matrix: [numFFTBins, numMelBins]
  const filterbank = new Float32Array(numFFTBins * numMelBins);
  for (let mel = 0; mel < numMelBins; mel++) {
    const left = melPoints[mel];
    const center = melPoints[mel + 1];
    const right = melPoints[mel + 2];
    for (let fftBin = 0; fftBin < numFFTBins; fftBin++) {
      const freq = fftBin * fftBinWidth;
      if (freq >= left && freq <= center) {
        filterbank[fftBin * numMelBins + mel] = (freq - left) / (center - left);
      } else if (freq > center && freq <= right) {
        filterbank[fftBin * numMelBins + mel] = (right - freq) / (right - center);
      }
    }
  }
  return tf.tensor2d(filterbank, [numFFTBins, numMelBins]);
}
```

**⚠️ CRITICAL: This filterbank must be created ONCE at startup and reused.** It's a constant. Don't recompute it on every inference.

**⚠️ CRITICAL: `fftBinWidth` calculation.** For FFT size 512 at 16kHz:
- `fftBinWidth = 16000 / 512 = 31.25 Hz`
- `numFFTBins = 257` (FFT size / 2 + 1)
- Double-check this matches `sampleRate / (2 * (numFFTBins - 1))`

#### 4d. Apply Filterbank and Log Transform
```javascript
// powerSpectrum: [96, 257]
// melFilterbank: [257, 64]
const melSpec = tf.matMul(powerSpectrum, melFilterbank); // [96, 64]
const logMelSpec = melSpec.add(0.001).log(); // log(mel + 0.001)
```

#### 4e. Final Shape
YAMNet expects input shape `[1, 96, 64]` (batch, frames, mel_bands). Reshape:
```javascript
const input = logMelSpec.expandDims(0); // [1, 96, 64]
```

**⚠️ VERIFY THE EXPECTED INPUT SHAPE by logging `model.inputs` after loading.** The TFHub TF.js model might expect a different shape (e.g., `[1, 96, 64, 1]` with a channel dim, or just `[96, 64]` without batch). Adapt accordingly. This is the single most important thing to verify.

### 5. YAMNet Model Loading and Inference

#### Model Source

The YAMNet TF.js model is available from TensorFlow Hub:
```
https://tfhub.dev/google/tfjs-model/yamnet/tfjs/1
```

Load with:
```javascript
import * as tf from '@tensorflow/tfjs';

const model = await tf.loadGraphModel(
  'https://tfhub.dev/google/tfjs-model/yamnet/tfjs/1',
  { fromTFHub: true }
);
```

**⚠️ CRITICAL: `{ fromTFHub: true }` is required.** Without it, TF.js won't know how to resolve the TFHub URL to the actual model.json path.

**⚠️ POSSIBLE ISSUE: The TFHub model might accept raw waveform instead of mel spectrogram.** Some TFHub exports include preprocessing in the graph. After loading, immediately inspect:
```javascript
console.log('Input shape:', model.inputs.map(i => i.shape));
console.log('Output shape:', model.outputs.map(o => o.shape));
```

If input shape is `[null]` or `[-1]` (1D waveform), the model handles preprocessing internally and you can skip Section 4 entirely — just pass the raw Float32Array as a 1D tensor. If input shape is `[null, 96, 64]` or similar, you need the mel spectrogram pipeline.

**Plan for both cases.** Implement mel spectrogram computation, but add a check after model load:
```javascript
const inputShape = model.inputs[0].shape;
const needsMelPreprocessing = inputShape.length > 2 || (inputShape.length === 2 && inputShape[1] === 64);
```

#### Inference
```javascript
async function classify(audioSamples) {
  return tf.tidy(() => {
    let input;
    if (needsMelPreprocessing) {
      input = computeMelSpectrogram(audioSamples); // [1, 96, 64]
    } else {
      input = tf.tensor1d(audioSamples); // Raw waveform
    }
    const output = model.predict(input);
    // Output might be a single tensor or array of tensors
    // YAMNet typically outputs [scores, embeddings, log_mel_spectrogram]
    // We only need scores
    const scores = Array.isArray(output) ? output[0] : output;
    return scores.dataSync(); // Float32Array of 521 values
  });
}
```

**⚠️ CRITICAL: `tf.tidy()` is essential.** Without it, every inference leaks GPU memory. The app will slow down and crash within minutes.

**⚠️ CRITICAL: `dataSync()` vs `data()`.** `dataSync()` blocks the main thread but is simpler. `data()` is async and non-blocking. For a single inference triggered by a volume spike, `dataSync()` is fine. Don't use it in a tight loop.

#### Model Warm-up
First inference with TF.js is slow (shader compilation on WebGL backend). Run a dummy inference on load:
```javascript
// After model loads, warm up with dummy data
const warmup = tf.zeros(model.inputs[0].shape.map(d => d === -1 || d === null ? 15600 : d));
model.predict(warmup).dispose ? model.predict(warmup).dispose() : null;
warmup.dispose();
```

### 6. Class Mapping and Sneeze Detection

YAMNet outputs 521 class scores. The relevant classes:

| Index | Class Name | Relevance |
|-------|-----------|-----------|
| 494 | Sneeze | ✅ Primary target |
| 493 | Cough | ❌ Common false positive |
| 0 | Speech | ❌ Background noise |
| 492 | Hiccup | ❌ Similar |
| 495 | Gasp | ❌ Similar |

**⚠️ IMPORTANT: Verify these indices.** The class map CSV is at:
https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv

Fetch this CSV at startup, parse it, and find the "Sneeze" class index dynamically rather than hardcoding. The index could differ between model versions.

**Detection logic:**
```javascript
const SNEEZE_THRESHOLD = 0.3; // Tunable — start here, adjust based on testing

function isSneezeDetected(scores, sneezeIndex) {
  const sneezeScore = scores[sneezeIndex];
  if (sneezeScore < SNEEZE_THRESHOLD) return false;

  // Optional: ensure sneeze is the top class among confusable sounds
  // This reduces false positives from coughs etc.
  const topIndex = scores.indexOf(Math.max(...scores));
  if (topIndex === sneezeIndex) return true;

  // Or: sneeze is above threshold even if not the very top class
  // (sometimes "Speech" scores high alongside sneeze)
  return sneezeScore >= SNEEZE_THRESHOLD;
}
```

**Threshold guidance:**
- 0.3 = more sensitive, might catch soft sneezes but more false positives
- 0.5 = balanced
- 0.7 = very confident only, might miss some sneezes
- Make this a user-adjustable slider in the UI

### 7. Response / "Bless You" Output

```javascript
const PHRASES = [
  "Bless you!",
  "Gesundheit!",
  "Salud!",
  "God bless you!",
  "À vos souhaits!",
  "Prosit!",
];

function sayBlessYou() {
  const phrase = PHRASES[Math.floor(Math.random() * PHRASES.length)];
  const utterance = new SpeechSynthesisUtterance(phrase);
  utterance.rate = 1.0;
  utterance.pitch = 1.1;
  speechSynthesis.cancel(); // Cancel any in-progress speech
  speechSynthesis.speak(utterance);
  return phrase;
}
```

**⚠️ Speech synthesis gotcha:** On mobile Safari, `speechSynthesis.speak()` must be called from a user gesture the first time. Add a "Start Listening" button that calls both `getUserMedia` and a silent `speechSynthesis.speak(new SpeechSynthesisUtterance(''))` to unlock both.

### 8. Cooldown

After a sneeze is detected:
1. Display the blessing text in the UI (animate in/out over ~2.5 seconds)
2. Speak the phrase
3. Ignore all volume spikes for **3 seconds** (a single sneeze can last 1-2 seconds and might re-trigger)
4. After cooldown, resume monitoring

Use a simple ref/flag:
```javascript
let cooldownUntil = 0;

function triggerBlessing() {
  if (Date.now() < cooldownUntil) return;
  cooldownUntil = Date.now() + 3000;
  sayBlessYou();
  // Update UI...
}
```

### 9. Fallback Resampling (if AudioContext sampleRate option unsupported)

If `new AudioContext({ sampleRate: 16000 })` doesn't work (check `audioCtx.sampleRate` after creation):

```javascript
function downsample(buffer, fromRate, toRate) {
  if (fromRate === toRate) return buffer;
  const ratio = fromRate / toRate;
  const newLength = Math.round(buffer.length / ratio);
  const result = new Float32Array(newLength);
  for (let i = 0; i < newLength; i++) {
    const srcIndex = i * ratio;
    const low = Math.floor(srcIndex);
    const high = Math.min(low + 1, buffer.length - 1);
    const frac = srcIndex - low;
    result[i] = buffer[low] * (1 - frac) + buffer[high] * frac;
  }
  return result;
}
```

This is linear interpolation — not perfect but adequate. Apply this in the `onaudioprocess` callback before writing to the ring buffer.

---

## Project Structure

```
sneeze-blesser/
├── index.html
├── package.json
├── vite.config.js
├── CLAUDE.md                    (this file)
├── src/
│   ├── main.jsx                 (React root)
│   ├── App.jsx                  (main app component)
│   ├── audio/
│   │   ├── AudioPipeline.js     (mic setup, AudioContext, routing)
│   │   ├── RingBuffer.js        (circular buffer class)
│   │   ├── VolumeMonitor.js     (RMS calculation + adaptive threshold)
│   │   └── MelSpectrogram.js    (framing, windowing, FFT, mel filterbank, log)
│   ├── model/
│   │   ├── YAMNetModel.js       (load model, warm up, run inference, manage lifecycle)
│   │   └── classMap.js          (fetch CSV, parse, expose sneeze index)
│   ├── detection/
│   │   └── SneezeDetector.js    (orchestrator: volume check → classify → cooldown → respond)
│   ├── speech/
│   │   └── blessYou.js          (phrase selection + speechSynthesis)
│   └── components/
│       ├── SneezeApp.jsx        (main UI with start/stop, visualizer, stats, settings)
│       ├── WaveformVisualizer.jsx
│       └── BlessingOverlay.jsx  (animated "Bless you!" popup)
```

## UI Requirements

- Large start/stop button (mic icon) — prominent, hard to miss
- Live audio waveform / volume meter — shows that mic is active
- Sneeze counter — total sneezes detected this session
- Sensitivity slider — adjusts `SNEEZE_THRESHOLD` (0.1 to 0.9)
- Spike sensitivity slider — adjusts `SPIKE_MULTIPLIER` (2x to 8x)
- Activity log — timestamped entries for "started listening", "spike detected", "sneeze classified (92%)", "said: Gesundheit!"
- Animated blessing overlay — large text that pops in when sneeze detected
- Model loading state — progress indicator while TF.js/YAMNet loads (~20MB)
- Dark theme preferred — the app likely runs in the background, so a non-glaring UI is nice

## Testing

- **No sneeze handy?** Play YouTube sneeze compilations on another device or via speakers
- **Verify model I/O** by logging shapes and sample outputs during development
- **Test false positive rejection:** Clap near the mic — should trigger Stage 1 (volume spike) but NOT Stage 2 (YAMNet should classify it as "Clapping", not "Sneeze"). Log the top-3 classes for debugging.
- **Test the threshold** by adjusting the slider and sneezing at different distances/volumes
- **Memory leak check:** Monitor `tf.memory().numTensors` over time — should stay stable. If it grows, tensors are leaking from missing `tf.tidy()` or `dispose()` calls.

## Known Gotchas Summary

1. **ScriptProcessorNode must connect to `destination`** to fire events
2. **`tf.tidy()` on every inference** or tensors leak and crash the tab
3. **Mel spectrogram parameters must match YAMNet's training exactly** — wrong hop size or mel range = garbage output
4. **YAMNet needs 15,600 samples for 96 frames**, not 15,360
5. **Check model input shape after loading** — TFHub model may accept raw waveform OR mel spectrogram
6. **Warm up the model** with a dummy inference to avoid lag on first real sneeze
7. **`{ fromTFHub: true }`** is required when loading from tfhub.dev
8. **`speechSynthesis.speak()`** needs a user gesture on mobile Safari
9. **Use `setInterval` not `requestAnimationFrame`** for volume monitor — RAF pauses in background tabs
10. **Fetch class map dynamically** — don't hardcode sneeze index; it might differ between model versions
11. **Adaptive volume threshold** — fixed thresholds don't work across environments; use running average
12. **Dispose the warm-up tensor** — easy to forget, first memory leak
