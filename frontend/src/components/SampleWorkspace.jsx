import React, { useCallback, useEffect, useRef, useState } from 'react';

async function readJson(res) {
  return res.json().catch(() => ({}));
}

/** One-click sample data: real small datasets, a domain, a trained base, and a specialized instance. */
export default function SampleWorkspace({ onDone, compact = false }) {
  const [state, setState] = useState({ status: 'idle', present: false, stage: '', stages_done: 0, stages_total: 7 });
  const [message, setMessage] = useState(null);
  const previous = useRef('idle');

  const refresh = useCallback(async () => {
    const res = await fetch('/api/sample');
    if (!res.ok) return;
    const data = await readJson(res);
    setState(data);
    if (previous.current === 'running' && data.status !== 'running') {
      if (data.status === 'completed') onDone?.();
      if (data.status === 'failed') setMessage({ type: 'error', text: data.error || 'The sample workspace failed.' });
    }
    previous.current = data.status;
  }, [onDone]);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, state.status === 'running' ? 1000 : 4000);
    return () => clearInterval(t);
  }, [refresh, state.status]);

  const load = async () => {
    setMessage(null);
    const res = await fetch('/api/sample/load', { method: 'POST' });
    const data = await readJson(res);
    if (!res.ok) setMessage({ type: 'error', text: typeof data.detail === 'string' ? data.detail : 'Could not start.' });
    else {
      previous.current = 'running';
      setState(data);
    }
  };

  const remove = async () => {
    if (!window.confirm('Remove the sample datasets, domain, base and instance? Your own data is not touched.')) return;
    const res = await fetch('/api/sample', { method: 'DELETE' });
    const data = await readJson(res);
    if (!res.ok) {
      setMessage({ type: 'error', text: typeof data.detail === 'string' ? data.detail : 'Could not remove.' });
      return;
    }
    setMessage({ type: 'success', text: `Removed ${data.removed.length} sample items.` });
    await refresh();
    onDone?.();
  };

  const running = state.status === 'running';
  const pct = Math.round(((state.stages_done || 0) / Math.max(1, state.stages_total || 1)) * 100);

  return (
    <div className="card-panel" style={compact ? { background: 'transparent' } : undefined}>
      {message && <div className={`notice ${message.type}`} style={{ marginBottom: 10 }}>{message.text}</div>}
      <h3>Sample data</h3>
      <p className="hint" style={{ margin: '6px 0 12px' }}>
        Want to see every page filled in? This adds 4 small datasets, a domain, a tiny base and an instance (about 30
        seconds on CPU). Remove it any time; your own work is not touched.
      </p>
      {running && (
        <div style={{ marginBottom: 12 }}>
          <div className="progress-track"><div className="progress-fill" style={{ width: `${pct}%` }} /></div>
          <div className="hint" style={{ marginTop: 6 }}>{state.stage} ({state.stages_done}/{state.stages_total})</div>
        </div>
      )}
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        <button className="btn btn-primary" disabled={running} onClick={load}>
          {running ? 'Preparing…' : state.present ? 'Fill in anything missing' : 'Load sample data'}
        </button>
        {state.present && !running && <button className="btn btn-secondary" onClick={remove}>Remove sample data</button>}
      </div>
    </div>
  );
}
