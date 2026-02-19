import { useState, useRef, useCallback, useEffect } from 'react';
import { loadModel, classify, isModelLoaded, getDevice, isSneezeLabel } from './model.js';
import { startAudio, stopAudio, setSpikeMultiplier } from './audio.js';
import { unlockSpeech, sayBlessYou } from './blessYou.js';

function timestamp() {
  return new Date().toLocaleTimeString('en-US', { hour12: false });
}

export default function App() {
  // Model preloading state
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState(null);
  const [loadingMessage, setLoadingMessage] = useState('Initializing...');

  // App state: idle (mic off) | listening (mic on)
  const [listening, setListening] = useState(false);
  const [sneezeCount, setSneezeCount] = useState(0);
  const [currentRMS, setCurrentRMS] = useState(0);
  const [activityLog, setActivityLog] = useState([]);
  const [blessingText, setBlessingText] = useState(null);
  const [sneezeThreshold, setSneezeThreshold] = useState(0.5);
  const [spikeMultiplierVal, setSpikeMultiplierVal] = useState(4);

  const cooldownRef = useRef(0);
  const thresholdRef = useRef(0.5);
  const blessingTimerRef = useRef(null);
  const classifyingRef = useRef(false);

  useEffect(() => { thresholdRef.current = sneezeThreshold; }, [sneezeThreshold]);
  useEffect(() => { setSpikeMultiplier(spikeMultiplierVal); }, [spikeMultiplierVal]);

  const addLog = useCallback((message, type = 'info') => {
    setActivityLog((prev) => {
      const next = [{ time: timestamp(), message, type }, ...prev];
      return next.length > 20 ? next.slice(0, 20) : next;
    });
  }, []);

  // Preload model on mount
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        await loadModel((progress) => {
          if (cancelled) return;
          if (progress.status === 'progress' && progress.progress != null) {
            const name = progress.name || progress.file || '';
            setLoadingMessage(`Downloading model... ${progress.progress.toFixed(0)}% (${name})`);
          } else if (progress.status === 'ready') {
            setLoadingMessage('Model ready!');
          } else if (progress.status) {
            setLoadingMessage(`${progress.status}...`);
          }
        });
        if (!cancelled) setModelReady(true);
      } catch (e) {
        if (!cancelled) setModelError(e.message);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  const handleVolumeUpdate = useCallback((rms) => {
    setCurrentRMS(rms);
  }, []);

  const handleSpike = useCallback(async (audioSamples) => {
    if (Date.now() < cooldownRef.current) return;
    if (classifyingRef.current) return;
    if (!isModelLoaded()) return;

    classifyingRef.current = true;
    addLog('Volume spike detected — classifying...', 'spike');

    try {
      const t0 = performance.now();
      const results = await classify(audioSamples);
      const inferenceMs = Math.round(performance.now() - t0);

      const sneezeScore = results
        .filter((r) => isSneezeLabel(r.label))
        .reduce((sum, r) => sum + r.score, 0);
      const top3 = results.slice(0, 3).map((r) => `${r.label} ${(r.score * 100).toFixed(1)}%`).join(' | ');
      addLog(
        `${top3} · Sneeze total: ${(sneezeScore * 100).toFixed(1)}% · ${inferenceMs}ms`,
        'classify',
      );
      if (sneezeScore >= thresholdRef.current) {
        cooldownRef.current = Date.now() + 3000;
        const phrase = sayBlessYou();
        setSneezeCount((c) => c + 1);
        setBlessingText(phrase);
        addLog(`Sneeze detected (${(sneezeScore * 100).toFixed(1)}%) — said: "${phrase}"`, 'sneeze');

        if (blessingTimerRef.current) clearTimeout(blessingTimerRef.current);
        blessingTimerRef.current = setTimeout(() => setBlessingText(null), 2500);
      }
    } catch (e) {
      addLog(`Classification error: ${e.message}`, 'error');
    } finally {
      classifyingRef.current = false;
    }
  }, [addLog]);

  const handleButtonClick = useCallback(async () => {
    if (listening) {
      // Stop
      stopAudio();
      if (blessingTimerRef.current) clearTimeout(blessingTimerRef.current);
      setBlessingText(null);
      setCurrentRMS(0);
      setListening(false);
      addLog('Stopped listening.', 'info');
      return;
    }

    // Start — unlock speech on user gesture
    unlockSpeech();
    setActivityLog([]);
    setSneezeCount(0);

    try {
      addLog('Starting microphone...', 'info');
      await startAudio(handleVolumeUpdate, handleSpike, spikeMultiplierVal);
      setListening(true);
      addLog('Ready — listening for sneezes!', 'info');
    } catch (e) {
      stopAudio();
      addLog(`Error: ${e.message}`, 'error');
    }
  }, [listening, addLog, handleVolumeUpdate, handleSpike, spikeMultiplierVal]);

  // Cleanup on unmount
  useEffect(() => {
    return () => { stopAudio(); };
  }, []);

  const volumeBars = 40;
  const normalizedRMS = Math.min(currentRMS / 0.5, 1);

  // Loading screen while model preloads
  if (!modelReady) {
    return (
      <>
        <style>{`
          @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.05); }
          }
          * { box-sizing: border-box; margin: 0; padding: 0; }
          body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #1a1a2e;
            color: #e0e0e0;
            min-height: 100vh;
          }
        `}</style>
        <div style={{
          display: 'flex', flexDirection: 'column', alignItems: 'center',
          justifyContent: 'center', minHeight: '100vh', padding: 24,
        }}>
          <h1 style={{ fontSize: 28, color: '#ffd700', marginBottom: 24 }}>
            Sneeze Blesser
          </h1>
          {modelError ? (
            <div style={{ textAlign: 'center' }}>
              <p style={{ color: '#f44336', fontSize: 16, marginBottom: 12 }}>
                Failed to load model
              </p>
              <p style={{ color: '#888', fontSize: 13 }}>{modelError}</p>
            </div>
          ) : (
            <div style={{ textAlign: 'center' }}>
              <div style={{
                width: 80, height: 80, borderRadius: '50%',
                background: '#333', display: 'flex', alignItems: 'center',
                justifyContent: 'center', fontSize: 32, margin: '0 auto 16px',
                animation: 'pulse 1.5s infinite',
              }}>
                🧠
              </div>
              <p style={{ color: '#aaa', fontSize: 14 }}>{loadingMessage}</p>
            </div>
          )}
        </div>
      </>
    );
  }

  return (
    <>
      <style>{`
        @keyframes scaleIn {
          from { transform: scale(0.3); opacity: 0; }
          to { transform: scale(1); opacity: 1; }
        }
        @keyframes fadeOut {
          from { opacity: 1; }
          to { opacity: 0; }
        }
        @keyframes pulse {
          0%, 100% { transform: scale(1); }
          50% { transform: scale(1.05); }
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
          font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
          background: #1a1a2e;
          color: #e0e0e0;
          min-height: 100vh;
        }
      `}</style>

      <div style={{
        maxWidth: 600,
        margin: '0 auto',
        padding: '24px 16px',
        minHeight: '100vh',
      }}>
        {/* Header */}
        <div style={{ textAlign: 'center', marginBottom: 32 }}>
          <h1 style={{ fontSize: 28, color: '#ffd700', marginBottom: 4 }}>
            Sneeze Blesser
          </h1>
          <p style={{ fontSize: 14, color: '#888' }}>
            AI-powered sneeze detection &amp; blessings
          </p>
          <p style={{ fontSize: 11, color: '#555', marginTop: 4 }}>
            Running on {getDevice() === 'webgpu' ? 'GPU (WebGPU)' : 'CPU (WASM)'}
          </p>
        </div>

        {/* Mic Button — toggle listening */}
        <div style={{ textAlign: 'center', marginBottom: 24 }}>
          <button onClick={handleButtonClick} style={{
            width: 100, height: 100, borderRadius: '50%',
            border: listening ? '3px solid #f44336' : 'none',
            cursor: 'pointer', fontSize: 36, color: 'white',
            background: listening
              ? 'linear-gradient(135deg, #f44336, #c62828)'
              : 'linear-gradient(135deg, #4CAF50, #2E7D32)',
            boxShadow: listening
              ? '0 4px 20px rgba(244,67,54,0.4)'
              : '0 4px 20px rgba(76,175,80,0.4)',
            transition: 'background 0.3s, box-shadow 0.3s, border 0.3s',
          }}>
            🎤
          </button>
          <p style={{ marginTop: 10, fontSize: 13, color: '#666' }}>
            {listening ? 'Tap to stop' : 'Tap to start listening'}
          </p>
        </div>

        {/* Sneeze Counter */}
        {listening && (
          <div style={{ textAlign: 'center', marginBottom: 20 }}>
            <span style={{ fontSize: 48, fontWeight: 'bold', color: '#ffd700' }}>
              {sneezeCount}
            </span>
            <p style={{ fontSize: 14, color: '#888' }}>sneezes detected</p>
          </div>
        )}

        {/* Volume Meter */}
        {listening && (
          <div style={{
            display: 'flex', gap: 2, justifyContent: 'center',
            alignItems: 'flex-end', height: 60, marginBottom: 24,
            padding: '0 20px',
          }}>
            {Array.from({ length: volumeBars }).map((_, i) => {
              const barThreshold = i / volumeBars;
              const active = normalizedRMS > barThreshold;
              const ratio = i / volumeBars;
              let color;
              if (ratio < 0.5) color = '#4CAF50';
              else if (ratio < 0.75) color = '#FFC107';
              else color = '#f44336';
              return (
                <div key={i} style={{
                  flex: 1, maxWidth: 10,
                  height: `${20 + (i / volumeBars) * 80}%`,
                  background: active ? color : '#333',
                  borderRadius: 2,
                  transition: 'background 0.05s',
                }} />
              );
            })}
          </div>
        )}

        {/* Settings */}
        <div style={{
          background: '#16213e', borderRadius: 12, padding: 16,
          marginBottom: 20,
        }}>
          <h3 style={{ fontSize: 14, color: '#888', marginBottom: 12 }}>Settings</h3>
          <div style={{ marginBottom: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 4 }}>
              <span>Sneeze Threshold</span>
              <span style={{ color: '#ffd700' }}>{sneezeThreshold.toFixed(1)}</span>
            </div>
            <input type="range" min="0.2" max="0.9" step="0.1"
              value={sneezeThreshold}
              onChange={(e) => setSneezeThreshold(parseFloat(e.target.value))}
              style={{ width: '100%', accentColor: '#ffd700' }}
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#666' }}>
              <span>Sensitive</span><span>Strict</span>
            </div>
          </div>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 4 }}>
              <span>Spike Sensitivity</span>
              <span style={{ color: '#ffd700' }}>{spikeMultiplierVal}x</span>
            </div>
            <input type="range" min="2" max="8" step="0.5"
              value={spikeMultiplierVal}
              onChange={(e) => setSpikeMultiplierVal(parseFloat(e.target.value))}
              style={{ width: '100%', accentColor: '#ffd700' }}
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#666' }}>
              <span>Sensitive</span><span>Strict</span>
            </div>
          </div>
        </div>

        {/* Activity Log */}
        <div style={{
          background: '#16213e', borderRadius: 12, padding: 16,
        }}>
          <h3 style={{ fontSize: 14, color: '#888', marginBottom: 12 }}>Activity Log</h3>
          <div style={{
            maxHeight: 300, overflowY: 'auto', fontSize: 12,
            fontFamily: 'monospace',
          }}>
            {activityLog.length === 0 && (
              <p style={{ color: '#555', fontStyle: 'italic' }}>No activity yet</p>
            )}
            {activityLog.map((entry, i) => {
              const colors = {
                info: '#888',
                spike: '#FFC107',
                classify: '#00BCD4',
                sneeze: '#4CAF50',
                error: '#f44336',
              };
              return (
                <div key={i} style={{
                  padding: '3px 0',
                  color: colors[entry.type] || '#888',
                  borderBottom: '1px solid #1a1a2e',
                }}>
                  <span style={{ color: '#555' }}>{entry.time}</span>{' '}
                  {entry.message}
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Blessing Overlay */}
      {blessingText && (
        <div style={{
          position: 'fixed', top: 0, left: 0, right: 0, bottom: 0,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          pointerEvents: 'none', zIndex: 1000,
        }}>
          <div style={{
            fontSize: 56, fontWeight: 'bold', color: '#ffd700',
            textShadow: '0 0 40px rgba(255,215,0,0.6), 0 0 80px rgba(255,215,0,0.3)',
            animation: 'scaleIn 0.3s ease-out, fadeOut 0.5s ease-in 2s forwards',
          }}>
            {blessingText}
          </div>
        </div>
      )}
    </>
  );
}
