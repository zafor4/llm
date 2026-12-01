import React, { useEffect, useState } from 'react';
import { ask, targetLabel } from './shared';

export default function CompareMode({ target, models, temperature, maxTokens }) {
  const [second, setSecond] = useState('');
  const [style, setStyle] = useState('raw');
  const [prompt, setPrompt] = useState('');
  const [busy, setBusy] = useState(false);
  const [results, setResults] = useState(null);

  const others = models.filter((m) => m.id !== target);

  // Keep the second model different from the first, whenever the first one changes.
  useEffect(() => {
    if (!second || second === target) setSecond(others[0]?.id || '');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target, models.length]);

  const first = models.find((m) => m.id === target);
  const other = models.find((m) => m.id === second);

  const run = async () => {
    if (!prompt.trim() || busy || !target || !second) return;
    setBusy(true);
    setResults(null);
    const body = (model) => ({ message: prompt, model, raw: style === 'raw', temperature, maxTokens });
    const [a, b] = await Promise.allSettled([ask(body(target)), ask(body(second))]);
    setResults({ a, b });
    setBusy(false);
  };

  const column = (model, outcome) => (
    <div className="card-panel" style={{ flex: 1, minWidth: 260 }}>
      <h3 style={{ fontSize: '0.95rem' }}>{model ? targetLabel(model) : 'No model'}</h3>
      {!outcome && <p className="hint" style={{ marginTop: 8 }}>{busy ? 'Answering…' : 'Run a comparison to see the answer here.'}</p>}
      {outcome?.status === 'fulfilled' && (
        <>
          <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.5, marginTop: 10 }}>{outcome.value.content || '(no text)'}</div>
          <div className="hint" style={{ marginTop: 10 }}>{outcome.value.model_used} · {outcome.value.latency_sec}s</div>
        </>
      )}
      {outcome?.status === 'rejected' && <div className="notice error" style={{ marginTop: 10, marginBottom: 0 }}>{outcome.reason.message}</div>}
    </div>
  );

  return (
    <div>
      <div className="card-panel">
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 12 }}>
          <div>
            <label className="field-label">First model (picked above)</label>
            <div className="form-input" style={{ display: 'flex', alignItems: 'center' }}>{first ? first.name : '—'}</div>
          </div>
          <div>
            <label className="field-label">Second model</label>
            <select className="form-select" value={second} onChange={(e) => setSecond(e.target.value)}>
              {others.length === 0 && <option value="">Add another model first</option>}
              {others.map((m) => <option key={m.id} value={m.id}>{targetLabel(m)}</option>)}
            </select>
          </div>
          <div>
            <label className="field-label">Answer style</label>
            <select className="form-select" value={style} onChange={(e) => setStyle(e.target.value)}>
              <option value="raw">Raw continuation</option>
              <option value="chat">Chat turn</option>
            </select>
          </div>
        </div>
        <label className="field-label">Prompt</label>
        <textarea className="form-textarea" rows={3} value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="The same prompt goes to both models." />
        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: 10 }}>
          <button className="btn btn-primary" disabled={busy || !prompt.trim() || !second} onClick={run}>
            {busy ? 'Comparing…' : 'Compare'}
          </button>
        </div>
      </div>

      <div style={{ display: 'flex', gap: 14, marginTop: 14, flexWrap: 'wrap' }}>
        {column(first, results?.a)}
        {column(other, results?.b)}
      </div>
    </div>
  );
}
