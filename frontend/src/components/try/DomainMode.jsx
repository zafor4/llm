import React, { useCallback, useEffect, useState } from 'react';
import { pct, targetLabel } from './shared';

function Summary({ summary }) {
  if (!summary) return null;
  return (
    <span className="hint">
      {summary.passed}/{summary.tasks} tasks passed · tools worked {pct(summary.tool_success_rate)} · format errors{' '}
      {pct(summary.format_error_rate)} · {summary.avg_steps} steps on average
    </span>
  );
}

export default function DomainMode({ target, models }) {
  const [domains, setDomains] = useState([]);
  const [domainId, setDomainId] = useState('');
  const [runs, setRuns] = useState([]);
  const [job, setJob] = useState(null);
  const [error, setError] = useState('');

  const loadDomains = useCallback(async () => {
    const res = await fetch('/api/domains');
    if (!res.ok) return;
    const data = await res.json();
    setDomains(data.domains || []);
    setDomainId((prev) => prev || data.domains?.[0]?.id || '');
  }, []);

  const loadRuns = useCallback(async (id) => {
    if (!id) return setRuns([]);
    const res = await fetch(`/api/domains/${encodeURIComponent(id)}/runs`);
    if (res.ok) setRuns((await res.json()).runs || []);
  }, []);

  useEffect(() => {
    loadDomains();
    fetch('/api/domains/job')
      .then((r) => r.json())
      .then((j) => {
        if (j.status === 'running') setJob(j);
      })
      .catch(() => {});
  }, [loadDomains]);

  useEffect(() => {
    loadRuns(domainId);
  }, [domainId, loadRuns]);

  // Poll the background run until it finishes, then show its saved result.
  useEffect(() => {
    if (job?.status !== 'running') return undefined;
    const timer = setInterval(async () => {
      const res = await fetch('/api/domains/job');
      const next = await res.json().catch(() => ({}));
      setJob(next);
      if (next.status !== 'running') {
        clearInterval(timer);
        loadRuns(domainId);
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [job?.status, domainId, loadRuns]);

  const start = async () => {
    setError('');
    try {
      const res = await fetch(`/api/domains/${encodeURIComponent(domainId)}/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ planner: target }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not start the run.');
      setJob(data.job || { status: 'running', done: 0, total: 0, passed: 0 });
    } catch (e) {
      setError(e.message);
    }
  };

  const domain = domains.find((d) => d.id === domainId);
  const running = job?.status === 'running';
  const targetName = targetLabel(models.find((m) => m.id === target) || { name: target, provider: '' });

  if (domains.length === 0) {
    return (
      <div className="card-panel empty-state">
        <p>No domains yet. A domain holds the practice tasks this check runs. Create one on the Domains page.</p>
      </div>
    );
  }

  return (
    <div>
      <p className="hint" style={{ marginBottom: 10 }}>
        Runs the domain's practice tasks on the model you picked above, the same way the Domains page does. The result is saved
        as a run on that domain, so you can compare models on the same tasks.
      </p>

      <div className="card-panel" style={{ display: 'flex', gap: 12, alignItems: 'flex-end', flexWrap: 'wrap' }}>
        <div style={{ flex: 1, minWidth: 220 }}>
          <label className="field-label">Domain</label>
          <select className="form-select" value={domainId} onChange={(e) => setDomainId(e.target.value)} disabled={running}>
            {domains.map((d) => <option key={d.id} value={d.id}>{d.name} · {d.task_count} tasks</option>)}
          </select>
        </div>
        <button className="btn btn-primary" disabled={running || !domain?.task_count || !target} onClick={start}>
          {running ? 'Running…' : `Run on ${targetName}`}
        </button>
      </div>

      {domain && !domain.task_count && <p className="hint" style={{ marginTop: 8 }}>This domain has no tasks yet.</p>}
      {running && (
        <p className="hint" style={{ marginTop: 10 }}>
          Task {job.done || 0} of {job.total || '?'} · {job.passed || 0} passed so far. A model that loads for the first time can take a moment.
        </p>
      )}
      {error && <div className="notice error" style={{ marginTop: 12 }}>{error}</div>}
      {job?.status === 'failed' && <div className="notice error" style={{ marginTop: 12 }}>{job.error || 'The run failed.'}</div>}

      <h3 style={{ fontFamily: 'var(--font-display)', margin: '18px 0 10px' }}>Saved runs for this domain</h3>
      {runs.length === 0 && <p className="hint">No runs yet.</p>}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {runs.map((r) => (
          <div key={r.id} className="card-panel" style={{ display: 'flex', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
            <div>
              <strong>{r.planner === target ? targetName : r.planner}</strong>
              <div><Summary summary={r.summary} /></div>
            </div>
            <span className="hint">{new Date(r.created_at * 1000).toLocaleString()}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
