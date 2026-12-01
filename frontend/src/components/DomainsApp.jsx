import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import SampleWorkspace from './SampleWorkspace';

const pct = (v) => `${Math.round((v || 0) * 100)}%`;

async function readJson(res) {
  return res.json().catch(() => ({}));
}

function errorText(data, fallback) {
  const d = data?.detail;
  if (typeof d === 'string') return d;
  if (d?.errors?.length) return `${d.message || fallback} ${d.errors.slice(0, 4).join(' · ')}`;
  return fallback;
}

function SummaryLine({ summary }) {
  if (!summary) return null;
  return (
    <span className="hint">
      {summary.passed}/{summary.tasks} tasks passed · tools worked {pct(summary.tool_success_rate)} · format errors{' '}
      {pct(summary.format_error_rate)} · {summary.avg_steps} steps on average
    </span>
  );
}

function TaskResult({ result }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="card-panel" style={{ marginBottom: 10 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'center' }}>
        <div>
          <h3 style={{ fontSize: '0.95rem' }}>
            {result.passed ? 'Passed' : 'Failed'} · {result.task_id}
          </h3>
          <div className="hint">{result.goal}</div>
        </div>
        <button className="btn btn-secondary" onClick={() => setOpen(!open)}>
          {open ? 'Hide steps' : 'Show steps'}
        </button>
      </div>
      <div style={{ marginTop: 8 }}>
        {result.checks.map((c, i) => (
          <div key={i} className="hint">
            {c.passed ? '✓' : '✗'} {c.name}
            {!c.passed ? ` — ${c.detail}` : ''}
          </div>
        ))}
        {result.planner_error && <div className="hint">✗ Model error: {result.planner_error}</div>}
      </div>
      {open && (
        <div style={{ marginTop: 10 }}>
          {result.trace.map((s, i) => (
            <pre key={i} className="hint" style={{ whiteSpace: 'pre-wrap', margin: '8px 0' }}>
              {`Step ${i + 1}: ${s.decision.thought}\n`}
              {s.decision.is_finish || !s.decision.tool
                ? `Finish: ${s.decision.final_answer ?? ''}`
                : `Call ${s.decision.tool}(${JSON.stringify(s.decision.params)})\n→ ${s.observation ?? ''}`}
            </pre>
          ))}
        </div>
      )}
    </div>
  );
}

export default function DomainsApp({ modelsList = [], onUseForTraining }) {
  const [domains, setDomains] = useState([]);
  const [view, setView] = useState('list'); // list | edit | detail
  const [current, setCurrent] = useState(null);
  const [tab, setTab] = useState('evaluate');
  const [notice, setNotice] = useState(null);
  const [specText, setSpecText] = useState('');
  const [checkErrors, setCheckErrors] = useState([]);
  const [editingId, setEditingId] = useState(null);
  const [planner, setPlanner] = useState('reference');
  const [job, setJob] = useState({ status: 'idle' });
  const [runs, setRuns] = useState([]);
  const [run, setRun] = useState(null);
  const pollRef = useRef(null);

  const flash = (type, text) => {
    setNotice({ type, text });
    setTimeout(() => setNotice(null), 5000);
  };

  const loadList = useCallback(async () => {
    const res = await fetch('/api/domains');
    if (!res.ok) return;
    setDomains((await readJson(res)).domains || []);
  }, []);

  const loadRuns = useCallback(async (id) => {
    const res = await fetch(`/api/domains/${encodeURIComponent(id)}/runs`);
    if (res.ok) setRuns((await readJson(res)).runs || []);
  }, []);

  const loadRun = useCallback(async (id, runId) => {
    const res = await fetch(`/api/domains/${encodeURIComponent(id)}/runs/${runId}`);
    if (res.ok) setRun(await readJson(res));
  }, []);

  const openDomain = useCallback(
    async (id) => {
      const res = await fetch(`/api/domains/${encodeURIComponent(id)}`);
      if (!res.ok) {
        flash('error', 'Could not open that domain.');
        return;
      }
      const data = await readJson(res);
      setCurrent(data);
      setRun(null);
      setTab('evaluate');
      setView('detail');
      await loadRuns(id);
      if (data.last_run?.id) await loadRun(id, data.last_run.id);
    },
    [loadRuns, loadRun]
  );

  useEffect(() => {
    loadList();
    return () => clearInterval(pollRef.current);
  }, [loadList]);

  const startEditor = async (domain) => {
    setCheckErrors([]);
    if (domain) {
      setEditingId(domain.id);
      setSpecText(JSON.stringify(domain.spec, null, 2));
    } else {
      const res = await fetch('/api/domains/template');
      const data = await readJson(res);
      setEditingId(null);
      setSpecText(JSON.stringify(data.spec, null, 2));
    }
    setView('edit');
  };

  const parseSpec = () => {
    try {
      return JSON.parse(specText);
    } catch (err) {
      setCheckErrors([`This is not valid JSON: ${err.message}`]);
      return null;
    }
  };

  const checkSpec = async () => {
    const spec = parseSpec();
    if (!spec) return;
    const res = await fetch('/api/domains/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ spec }),
    });
    const data = await readJson(res);
    setCheckErrors(data.errors || []);
    if (data.valid) flash('success', 'The domain looks good.');
  };

  const saveSpec = async () => {
    const spec = parseSpec();
    if (!spec) return;
    const res = await fetch(editingId ? `/api/domains/${encodeURIComponent(editingId)}` : '/api/domains', {
      method: editingId ? 'PUT' : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ spec }),
    });
    const data = await readJson(res);
    if (!res.ok) {
      setCheckErrors(data?.detail?.errors || [errorText(data, 'Could not save the domain.')]);
      return;
    }
    flash('success', `${data.name} saved.`);
    await loadList();
    await openDomain(data.id);
  };

  const removeDomain = async (id) => {
    if (!window.confirm(`Delete ${id} and its runs?`)) return;
    const res = await fetch(`/api/domains/${encodeURIComponent(id)}`, { method: 'DELETE' });
    if (!res.ok) {
      flash('error', 'Could not delete that domain.');
      return;
    }
    setView('list');
    await loadList();
  };

  const pollJob = (domainId) => {
    clearInterval(pollRef.current);
    pollRef.current = setInterval(async () => {
      const res = await fetch('/api/domains/job');
      if (!res.ok) return;
      const data = await readJson(res);
      setJob(data);
      if (data.status !== 'running') {
        clearInterval(pollRef.current);
        await loadRuns(domainId);
        await loadList();
        if (data.status === 'failed') flash('error', data.error || 'The run failed.');
        if (data.run_id) await loadRun(domainId, data.run_id);
        const fresh = await fetch(`/api/domains/${encodeURIComponent(domainId)}`);
        if (fresh.ok) setCurrent(await readJson(fresh));
      }
    }, 800);
  };

  const startRun = async () => {
    const res = await fetch(`/api/domains/${encodeURIComponent(current.id)}/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ planner }),
    });
    const data = await readJson(res);
    if (!res.ok) {
      flash('error', errorText(data, 'Could not start the run.'));
      return;
    }
    setJob(data.job);
    pollJob(current.id);
  };

  const cancelRun = async () => {
    await fetch('/api/domains/job/cancel', { method: 'POST' });
  };

  const exportRun = async (passedOnly) => {
    const res = await fetch(`/api/domains/${encodeURIComponent(current.id)}/runs/${run.id}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ only_passed: passedOnly }),
    });
    const data = await readJson(res);
    if (!res.ok) {
      flash('error', errorText(data, 'Could not export traces.'));
      return;
    }
    flash('success', `Saved ${data.dataset.sample_count} steps as the dataset "${data.dataset.name}".`);
    await loadRun(current.id, run.id);
    await loadRuns(current.id);
  };

  const running = job.status === 'running';

  return (
    <div>
      {notice && <div className={`notice ${notice.type}`}>{notice.text}</div>}

      {view === 'list' && (
        <>
          <div className="page-toolbar">
            <div style={{ display: 'flex', gap: 8 }}>
              <button className="btn btn-secondary" onClick={loadList}><RefreshCw size={14} /> Refresh</button>
              <button className="btn btn-primary" onClick={() => startEditor(null)}>New domain</button>
            </div>
          </div>
          <div className="model-grid">
            {domains.map((d) => (
              <div key={d.id} className="card-panel">
                <h3>{d.name}</h3>
                <div className="hint" style={{ margin: '6px 0 10px' }}>{d.description || 'No description.'}</div>
                <div className="hint">{d.tool_count} tools · {d.task_count} tasks</div>
                {d.last_run ? (
                  <div style={{ marginTop: 6 }}>
                    <SummaryLine summary={d.last_run.summary} />
                    <div className="hint">Last run: {d.last_run.planner}</div>
                  </div>
                ) : (
                  <div className="hint" style={{ marginTop: 6 }}>Not run yet.</div>
                )}
                <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
                  <button className="btn btn-primary" onClick={() => openDomain(d.id)}>Open</button>
                  <button className="btn btn-secondary" onClick={() => removeDomain(d.id)}>Delete</button>
                </div>
              </div>
            ))}
            {domains.length === 0 && (
              <div className="card-panel empty-state" style={{ gridColumn: '1 / -1' }}>
                <p>No domains yet. New domain starts from a working example, or load the sample data.</p>
                <div style={{ marginTop: 14, textAlign: 'left' }}>
                  <SampleWorkspace compact onDone={loadList} />
                </div>
              </div>
            )}
          </div>
        </>
      )}

      {view === 'edit' && (
        <div className="card-panel">
          <h3 style={{ marginBottom: 6 }}>{editingId ? 'Edit domain' : 'New domain'}</h3>
          <p className="hint" style={{ marginBottom: 12 }}>
            Tools read and change sample data held in memory, so nothing outside the run is touched. Each task lists
            what must happen for it to count as passed. A reference plan is the correct sequence of steps; it proves
            the task is solvable and gives you training examples without needing a model.
          </p>
          <textarea
            className="form-textarea code-font"
            rows={26}
            value={specText}
            onChange={(e) => setSpecText(e.target.value)}
            spellCheck={false}
          />
          {checkErrors.length > 0 && (
            <div className="notice error" style={{ marginTop: 10 }}>
              {checkErrors.map((e, i) => <div key={i}>{e}</div>)}
            </div>
          )}
          <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
            <button className="btn btn-secondary" onClick={checkSpec}>Check</button>
            <button className="btn btn-primary" onClick={saveSpec}>Save</button>
            <button
              className="btn btn-secondary"
              onClick={() => (editingId ? openDomain(editingId) : setView('list'))}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {view === 'detail' && current && (
        <>
          <div className="page-header">
            <div>
              <h3>{current.name}</h3>
              <p className="hint">{current.description}</p>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button className="btn btn-secondary" onClick={() => startEditor(current)}>Edit</button>
              <button className="btn btn-secondary" onClick={() => { setView('list'); loadList(); }}>All domains</button>
            </div>
          </div>

          <div className="soft-tabs">
            {[['evaluate', 'Evaluate'], ['runs', 'Past runs'], ['setup', 'Tools and tasks']].map(([id, label]) => (
              <button key={id} className={`btn ${tab === id ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setTab(id)}>
                {label}
              </button>
            ))}
          </div>

          {tab === 'evaluate' && (
            <>
              <div className="card-panel" style={{ marginBottom: 14 }}>
                <label className="field-label">Who plays the agent?</label>
                <select className="form-select" value={planner} onChange={(e) => setPlanner(e.target.value)} disabled={running}>
                  <option value="reference">Reference plans (checks the tasks are solvable)</option>
                  {modelsList.map((m) => (
                    <option key={m.id || m} value={m.id || m}>{m.name || m.id || m}</option>
                  ))}
                </select>
                <p className="hint" style={{ marginTop: 6 }}>
                  A model must produce the JSON action format shown in the prompt. Small models often fail this; that is
                  what the score measures.
                </p>
                <div style={{ display: 'flex', gap: 8, marginTop: 12, alignItems: 'center' }}>
                  <button className="btn btn-primary" disabled={running} onClick={startRun}>
                    {running ? 'Running…' : 'Run tasks'}
                  </button>
                  {running && <button className="btn btn-secondary" onClick={cancelRun}>Stop</button>}
                  {running && <span className="hint">{job.done}/{job.total || current.task_count} done</span>}
                </div>
              </div>

              {run && (
                <>
                  <div className="card-panel" style={{ marginBottom: 14 }}>
                    <h3 style={{ fontSize: '0.95rem' }}>Latest run · {run.planner}</h3>
                    <SummaryLine summary={run.summary} />
                    {run.spec_hash !== current.spec_hash && (
                      <div className="hint">The domain changed since this run.</div>
                    )}
                    <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
                      <button className="btn btn-secondary" onClick={() => exportRun(true)}>
                        Save passing attempts as a dataset
                      </button>
                      {run.exported_dataset && (
                        <button className="btn btn-primary" onClick={() => onUseForTraining?.(run.exported_dataset)}>
                          Train with {run.exported_dataset}
                        </button>
                      )}
                    </div>
                  </div>
                  {run.results.map((r) => <TaskResult key={r.task_id} result={r} />)}
                </>
              )}
              {!run && <div className="card-panel empty-state"><p>No runs yet. Run the tasks to see results.</p></div>}
            </>
          )}

          {tab === 'runs' && (
            <div>
              {runs.map((r) => (
                <div key={r.id} className="card-panel" style={{ marginBottom: 10 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                    <div>
                      <h3 style={{ fontSize: '0.95rem' }}>{r.planner}</h3>
                      <SummaryLine summary={r.summary} />
                      <div className="hint">{new Date(r.created_at * 1000).toLocaleString()}</div>
                    </div>
                    <button className="btn btn-secondary" onClick={() => { loadRun(current.id, r.id); setTab('evaluate'); }}>
                      Open
                    </button>
                  </div>
                </div>
              ))}
              {runs.length === 0 && <div className="card-panel empty-state"><p>No runs yet.</p></div>}
            </div>
          )}

          {tab === 'setup' && (
            <div className="model-grid">
              <div className="card-panel">
                <h3>Tools</h3>
                {current.spec.tools.map((t) => (
                  <div key={t.name} style={{ marginTop: 8 }}>
                    <div className="code-font">{t.name}({Object.keys(t.parameters).join(', ')})</div>
                    <div className="hint">{t.description}</div>
                  </div>
                ))}
              </div>
              <div className="card-panel">
                <h3>Tasks</h3>
                {current.spec.tasks.map((t) => (
                  <div key={t.id} style={{ marginTop: 8 }}>
                    <div className="code-font">{t.id}{t.reference_plan.length ? '' : ' (no reference plan)'}</div>
                    <div className="hint">{t.goal}</div>
                  </div>
                ))}
                <div style={{ marginTop: 14 }}>
                  <button className="btn btn-secondary" onClick={() => removeDomain(current.id)}>Delete domain</button>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
