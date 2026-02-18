class RingBuffer {
  constructor(capacity) {
    this.buffer = new Float32Array(capacity);
    this.writePos = 0;
    this.filled = false;
  }

  write(samples) {
    for (let i = 0; i < samples.length; i++) {
      this.buffer[this.writePos] = samples[i];
      this.writePos = (this.writePos + 1) % this.buffer.length;
      if (this.writePos === 0) this.filled = true;
    }
  }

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

const AVERAGE_WINDOW = 100; // ~5s at 20 checks/sec
const MIN_ABSOLUTE_RMS = 0.05;
const YAMNET_SAMPLES = 15600; // 96 frames * 160 hop + 400 window - 160

let audioCtx = null;
let source = null;
let processor = null;
let analyser = null;
let ringBuffer = null;
let intervalId = null;
let rmsHistory = [];
let spikeMultiplier = 4;

export function setSpikeMultiplier(value) {
  spikeMultiplier = value;
}

function isSpike(currentRMS) {
  rmsHistory.push(currentRMS);
  if (rmsHistory.length > AVERAGE_WINDOW) rmsHistory.shift();
  const avg = rmsHistory.reduce((a, b) => a + b, 0) / rmsHistory.length;
  return currentRMS > Math.max(avg * spikeMultiplier, MIN_ABSOLUTE_RMS);
}

export async function startAudio(onVolumeUpdate, onSpike, initialSpikeMultiplier) {
  spikeMultiplier = initialSpikeMultiplier;
  rmsHistory = [];

  audioCtx = new AudioContext({ sampleRate: 16000 });
  const actualRate = audioCtx.sampleRate;
  const needsResample = actualRate !== 16000;

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  source = audioCtx.createMediaStreamSource(stream);

  ringBuffer = new RingBuffer(32000); // 2s at 16kHz

  // ScriptProcessorNode for raw PCM capture
  processor = audioCtx.createScriptProcessor(4096, 1, 1);
  processor.onaudioprocess = (e) => {
    if (!ringBuffer) return;
    let samples = e.inputBuffer.getChannelData(0);
    if (needsResample) {
      samples = downsample(samples, actualRate, 16000);
    }
    ringBuffer.write(samples);
  };
  source.connect(processor);
  // Must connect to destination for onaudioprocess to fire
  processor.connect(audioCtx.destination);

  // AnalyserNode for cheap volume monitoring
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 2048;
  source.connect(analyser);

  const dataArray = new Float32Array(analyser.fftSize);

  intervalId = setInterval(() => {
    analyser.getFloatTimeDomainData(dataArray);
    let sum = 0;
    for (let i = 0; i < dataArray.length; i++) {
      sum += dataArray[i] * dataArray[i];
    }
    const rms = Math.sqrt(sum / dataArray.length);
    onVolumeUpdate(rms);

    if (isSpike(rms)) {
      const audio = ringBuffer.readLast(YAMNET_SAMPLES);
      onSpike(audio);
    }
  }, 50);
}

export function stopAudio() {
  if (intervalId) {
    clearInterval(intervalId);
    intervalId = null;
  }
  if (processor) {
    processor.disconnect();
    processor = null;
  }
  if (analyser) {
    analyser.disconnect();
    analyser = null;
  }
  if (source) {
    source.mediaStream.getTracks().forEach((t) => t.stop());
    source.disconnect();
    source = null;
  }
  if (audioCtx) {
    audioCtx.close();
    audioCtx = null;
  }
  ringBuffer = null;
  rmsHistory = [];
}
