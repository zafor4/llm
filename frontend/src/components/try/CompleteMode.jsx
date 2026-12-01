import React, { useState } from 'react';
import { ask } from './shared';

export default function CompleteMode({ target, temperature, maxTokens }) {
  const [prompt, setPrompt] = useState('');
  const [runs, setRuns] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const run = async () => {
    if (!prompt.trim() || busy || !target) return;
    setBusy(true);
    setError('');
    try {
      const data = await ask({ message: prompt, model: target, raw: true, temperature, maxTokens });
      setRuns((prev) => [{ prompt, text: data.content, model: data.model_used, latency: data.latency_sec, id: Date.now() }, ...prev]);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <p className="hint" style={{ marginBottom: 10 }}>
        Your text goes to the model exactly as written, with no chat template. It shows what the model does with plain text,
        which is how a base model is meant to be used.
      </p>
      <div className="card-panel">
        <textarea
          className="form-textarea"
          rows={4}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run();
          }}
          placeholder="Start a sentence. The model continues it."
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
          <span className="hint">Ctrl+Enter to continue</span>
          <div style={{ display: 'flex', gap: 8 }}>
            {runs.length > 0 && <button className="btn btn-secondary" onClick={() => setRuns([])}>Clear results</button>}
            <button className="btn btn-primary" disabled={busy || !prompt.trim()} onClick={run}>
              {busy ? 'Continuing…' : 'Continue'}
            </button>
          </div>
        </div>
      </div>

      {error && <div className="notice error" style={{ marginTop: 12 }}>{error}</div>}

      <div style={{ display: 'flex', flexDirection: 'column', gap: 12, marginTop: 14 }}>
        {runs.map((r) => (
          <div key={r.id} className="card-panel">
            <div className="hint" style={{ whiteSpace: 'pre-wrap' }}>{r.prompt}</div>
            <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.5, marginTop: 6 }}>
              <strong>{r.text || '(no text)'}</strong>
            </div>
            <div className="hint" style={{ marginTop: 8 }}>{r.model} · {r.latency}s</div>
          </div>
        ))}
      </div>
    </div>
  );
}
