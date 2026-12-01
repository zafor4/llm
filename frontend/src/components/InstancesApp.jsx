import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import DatasetPicker from './DatasetPicker';
import SampleWorkspace from './SampleWorkspace';
import ResourceAllocation, { DEFAULT_ALLOCATION, allocationPayload } from './ResourceAllocation';

const STEP_PRESETS = [
  { steps: 50, label: 'Quick (50)' },
  { steps: 100, label: 'Standard (100)' },
  { steps: 250, label: 'Longer (250)' },
];

async function readJson(res) {
  return res.json().catch(() => ({}));
}

const detailText = (data, fallback) => (typeof data?.detail === 'string' ? data.detail : fallback);
const fmt = (v) => (v === null || v === undefined ? '—' : Number(v).toFixed(2));

function VersionMetrics({ metrics }) {
  if (!metrics || metrics.domain_ppl_before === undefined) return null;
  const ratio = metrics.retention_ratio;
  return (
    <div className="hint" style={{ marginTop: 4 }}>
      Domain fit (lower is better): {fmt(metrics.domain_ppl_before)} → <strong>{fmt(metrics.domain_ppl_after)}</strong>
      <br />
      Old skills check: {fmt(metrics.reference_ppl_before)} → {fmt(metrics.reference_ppl_after)}
      {ratio ? ` (×${ratio}; close to 1 means it kept what it knew)` : ''}
    </div>
  );
}

function SpecializePanel({ instance, datasets, busy, onStart, onNeedDataset }) {
  const [datasetIds, setDatasetIds] = useState([]);
  const [replayId, setReplayId] = useState('');
  const [replayShare, setReplayShare] = useState(25);
  const [steps, setSteps] = useState(100);
  const [lr, setLr] = useState(0.0002);
  const [allocation, setAllocation] = useState(DEFAULT_ALLOCATION);

  const submit = () =>
    onStart(instance.id, {
      dataset_ids: datasetIds,
      replay_dataset_id: replayId || null,
      replay_ratio: replayId ? replayShare / 100 : 0,
      max_steps: steps,
      learning_rate: lr,
      ...allocationPayload(allocation),
    });

  return (
    <div style={{ marginTop: 14, borderTop: '1px solid var(--border-subtle)', paddingTop: 14 }}>
      <h3 style={{ fontSize: '0.95rem', marginBottom: 6 }}>Specialize {instance.name}</h3>
      <p className="hint" style={{ marginBottom: 10 }}>
        Train this replica on domain data. The base <strong>{instance.base_id}</strong> is not touched, and you can roll
        this instance back afterwards.
      </p>

      <label className="field-label">Domain datasets</label>
      <DatasetPicker datasets={datasets} selected={datasetIds} onChange={setDatasetIds} onNeedDataset={onNeedDataset} disabled={busy} />

      <label className="field-label">Keep old abilities with a replay dataset (optional)</label>
      <select className="form-select" value={replayId} onChange={(e) => setReplayId(e.target.value)} disabled={busy}>
        <option value="">None — train only on the domain data</option>
        {datasets.map((d) => (
          <option key={d.id} value={d.id}>{d.name} · {d.sample_count} samples</option>
        ))}
      </select>
      {replayId && (
        <>
          <label className="field-label">Share of training from the replay data: {replayShare}%</label>
          <input type="range" min={5} max={60} step={5} value={replayShare} disabled={busy} onChange={(e) => setReplayShare(+e.target.value)} style={{ width: '100%' }} />
          <p className="hint">The replay data is also used to check afterwards how much of the old skill survived.</p>
        </>
      )}

      <label className="field-label">How long?</label>
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        {STEP_PRESETS.map((p) => (
          <button key={p.steps} type="button" disabled={busy} className={`btn ${steps === p.steps ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setSteps(p.steps)}>
            {p.label}
          </button>
        ))}
        <input className="form-input" style={{ width: 110 }} type="number" min={1} value={steps} disabled={busy} onChange={(e) => setSteps(+e.target.value)} />
      </div>
      <label className="field-label">Learning rate (gentle values protect old skills)</label>
      <input className="form-input" type="number" step="0.0001" value={lr} disabled={busy} onChange={(e) => setLr(+e.target.value)} />

      <div style={{ marginTop: 12 }}>
        <ResourceAllocation value={allocation} onChange={setAllocation} disabled={busy} />
      </div>

      <button className="btn btn-primary" style={{ marginTop: 12 }} disabled={busy || datasetIds.length === 0} onClick={submit}>
        {busy ? 'A job is running…' : 'Start specializing'}
      </button>
    </div>
  );
}

export default function InstancesApp({ preselectBase, onBaseConsumed, onSelectModel, onRefresh, onNeedDataset, onGoDomains }) {
  const [ready, setReady] = useState(false);
  const [instances, setInstances] = useState([]);
  const [bases, setBases] = useState([]);
  const [domains, setDomains] = useState([]);
  const [datasets, setDatasets] = useState([]);
  const [status, setStatus] = useState(null);
  const [tab, setTab] = useState(preselectBase ? 'new' : 'instances');
  const [open, setOpen] = useState({}); // id -> 'train' | 'versions'
  const [notice, setNotice] = useState(null);

  const [baseId, setBaseId] = useState(preselectBase || '');
  const [name, setName] = useState('');
  const [domainId, setDomainId] = useState('');
  const [domainLabel, setDomainLabel] = useState('');
  const [notes, setNotes] = useState('');
  const wasTraining = useRef(false);

  const flash = (type, text) => {
    setNotice({ type, text });
    setTimeout(() => setNotice(null), 5500);
  };

  const load = useCallback(async () => {
    const [i, b, d, ds] = await Promise.all([
      fetch('/api/instances').then(readJson),
      fetch('/api/instances/bases').then(readJson),
      fetch('/api/domains').then(readJson),
      fetch('/api/datasets').then(readJson),
    ]);
    setInstances(i.instances || []);
    setBases(b.bases || []);
    setDomains(d.domains || []);
    setDatasets(ds.datasets || []);
    setReady(true);
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (preselectBase) {
      setBaseId(preselectBase);
      setTab('new');
      onBaseConsumed?.();
    }
  }, [preselectBase, onBaseConsumed]);

  useEffect(() => {
    const tick = async () => {
      const res = await fetch('/api/trainer/status');
      if (!res.ok) return;
      const data = await readJson(res);
      setStatus(data);
      if (wasTraining.current && !data.is_training) {
        load();
        onRefresh?.();
        if (data.status === 'COMPLETED' && data.instance_id) flash('success', `${data.instance_id} has a new version.`);
        if (data.status === 'CANCELLED') flash('success', 'Stopped. The instance is unchanged.');
        if (data.status === 'ERROR') flash('error', data.error_message || 'The job failed. The instance is unchanged.');
      }
      wasTraining.current = !!data.is_training;
    };
    tick();
    const t = setInterval(tick, 1000);
    return () => clearInterval(t);
  }, [load, onRefresh]);

  const post = async (url, body) => {
    const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    const data = await readJson(res);
    if (!res.ok) throw new Error(detailText(data, 'Something went wrong.'));
    return data;
  };

  const replicable = bases.filter((b) => b.can_replicate);
  const busy = !!status?.is_training;

  const createInstance = async () => {
    try {
      const created = await post('/api/instances', {
        base_id: baseId,
        name: name.trim(),
        domain_id: domainId,
        domain_label: domainLabel,
        notes,
      });
      flash('success', `${created.name} was created. The base ${baseId} is now locked.`);
      setName('');
      setNotes('');
      await load();
      onRefresh?.();
      setOpen({ [created.id]: 'train' });
      setTab('instances');
    } catch (e) {
      flash('error', e.message);
    }
  };

  const startSpecialize = async (id, body) => {
    try {
      await post(`/api/instances/${encodeURIComponent(id)}/train`, body);
      flash('success', 'Specialization started.');
    } catch (e) {
      flash('error', e.message);
    }
  };

  const act = async (fn, okText) => {
    try {
      await fn();
      if (okText) flash('success', okText);
      await load();
      onRefresh?.();
    } catch (e) {
      flash('error', e.message);
    }
  };

  const removeInstance = (id) => {
    if (!window.confirm(`Delete ${id} and all its versions?`)) return;
    act(async () => {
      const res = await fetch(`/api/instances/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (!res.ok) throw new Error(detailText(await readJson(res), 'Could not delete.'));
    }, `${id} deleted.`);
  };

  const useModel = (id) =>
    act(async () => {
      await post('/api/models/load', { model_name: id, activate: true });
      onSelectModel?.(id);
    }, `${id} is now the model you are using.`);

  const trainingHere = (id) => busy && status?.instance_id === id;
  const pct = Math.min(100, ((status?.current_step || 0) / Math.max(1, status?.total_steps || 1)) * 100);

  return (
    <div>
      {notice && <div className={`notice ${notice.type}`}>{notice.text}</div>}

      <div className="soft-tabs" style={{ justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          {[['instances', `Instances (${instances.length})`], ['new', 'New instance']].map(([id, label]) => (
            <button key={id} className={`btn ${tab === id ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setTab(id)}>{label}</button>
          ))}
        </div>
        <button className="btn btn-secondary" onClick={load}><RefreshCw size={14} /> Refresh</button>
      </div>

      {tab === 'instances' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {instances.map((inst) => {
            const latest = inst.versions?.[inst.versions.length - 1];
            const live = inst.versions?.find((v) => v.version === inst.version);
            const mode = open[inst.id];
            return (
              <div key={inst.id} className="card-panel">
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
                  <div>
                    <h3>{inst.name}</h3>
                    <div className="hint">
                      {inst.domain_label || 'No domain'} · from {inst.base_id} · version {inst.version} of {latest?.version}
                    </div>
                  </div>
                  <span className="chip">Instance</span>
                </div>
                <VersionMetrics metrics={live?.metrics} />

                {trainingHere(inst.id) && (
                  <div style={{ marginTop: 12 }}>
                    <div className="progress-track"><div className="progress-fill" style={{ width: `${pct}%` }} /></div>
                    <div className="hint" style={{ marginTop: 6 }}>
                      Step {status.current_step} / {status.total_steps} · {status.allocation?.device?.toUpperCase()}
                      {status.replay ? ` · ${status.replay.samples} replay samples` : ''}
                    </div>
                    <button className="btn btn-secondary" style={{ marginTop: 8 }} onClick={() => fetch('/api/trainer/cancel', { method: 'POST' })}>Stop</button>
                  </div>
                )}

                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 12 }}>
                  <button className="btn btn-primary" onClick={() => setOpen({ ...open, [inst.id]: mode === 'train' ? null : 'train' })}>
                    {mode === 'train' ? 'Hide' : 'Specialize'}
                  </button>
                  <button className="btn btn-secondary" onClick={() => setOpen({ ...open, [inst.id]: mode === 'versions' ? null : 'versions' })}>
                    Versions ({inst.versions?.length})
                  </button>
                  <button className="btn btn-secondary" onClick={() => useModel(inst.id)}>Use this</button>
                  {inst.domain_id && <button className="btn btn-secondary" onClick={onGoDomains}>Open domain</button>}
                  <button className="btn btn-secondary" disabled={trainingHere(inst.id)} onClick={() => removeInstance(inst.id)}>Delete</button>
                </div>

                {mode === 'train' && (
                  <SpecializePanel instance={inst} datasets={datasets} busy={busy} onStart={startSpecialize} onNeedDataset={onNeedDataset} />
                )}

                {mode === 'versions' && (
                  <div style={{ marginTop: 14 }}>
                    {[...inst.versions].reverse().map((v) => (
                      <div key={v.version} style={{ padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                          <div>
                            <strong>v{v.version}</strong> {v.version === inst.version && <span className="chip on">Live</span>}
                            <div className="hint">{v.note}{v.steps ? ` · ${v.steps} steps` : ''} · {new Date(v.created_at * 1000).toLocaleString()}</div>
                            {v.datasets?.length > 0 && <div className="hint">Data: {v.datasets.join(', ')}</div>}
                            <VersionMetrics metrics={v.metrics} />
                          </div>
                          {v.version !== inst.version && v.snapshot && (
                            <button
                              className="btn btn-secondary"
                              disabled={trainingHere(inst.id)}
                              onClick={() => act(() => post(`/api/instances/${encodeURIComponent(inst.id)}/rollback`, { version: v.version }), `${inst.name} is now on v${v.version}.`)}
                            >
                              Switch to this
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
          {ready && instances.length === 0 && (
            <div className="card-panel empty-state">
              <p>No instances yet. Open New instance to replicate a base for a domain, or load the sample data to see one.</p>
              <div style={{ marginTop: 14, textAlign: 'left' }}>
                <SampleWorkspace compact onDone={() => { load(); onRefresh?.(); }} />
              </div>
            </div>
          )}
        </div>
      )}

      {tab === 'new' && (
        <div className="card-panel">
          <h3 style={{ marginBottom: 8 }}>Replicate a base for a domain</h3>
          <p className="hint" style={{ marginBottom: 12 }}>
            This copies the base&apos;s weights into a new instance and locks the base so it stays as it is.
          </p>
          {replicable.length === 0 ? (
            <p className="hint">
              No base can be replicated yet. Train a model first. Hugging Face and Ollama models can be added as models but cannot be
              replicated until an adapter backend exists.
            </p>
          ) : (
            <>
              <label className="field-label">Base</label>
              <select className="form-select" value={baseId} onChange={(e) => setBaseId(e.target.value)}>
                <option value="">Choose a base…</option>
                {replicable.map((b) => <option key={b.id} value={b.id}>{b.name}{b.locked ? ' (locked)' : ''}</option>)}
              </select>

              <label className="field-label">Instance name</label>
              <input className="form-input" value={name} onChange={(e) => setName(e.target.value)} placeholder="shop-assistant" />

              <label className="field-label">Domain</label>
              <select className="form-select" value={domainId} onChange={(e) => setDomainId(e.target.value)}>
                <option value="">No defined domain yet</option>
                {domains.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
              </select>
              {!domainId && (
                <>
                  <label className="field-label">Or describe it</label>
                  <input className="form-input" value={domainLabel} onChange={(e) => setDomainLabel(e.target.value)} placeholder="E-commerce" />
                </>
              )}
              <p className="hint" style={{ marginTop: 6 }}>
                A defined domain gives the instance tools and practice tasks to be measured on.{' '}
                <button className="btn btn-secondary" type="button" onClick={onGoDomains}>Define a domain</button>
              </p>

              <label className="field-label">Notes (optional)</label>
              <input className="form-input" value={notes} onChange={(e) => setNotes(e.target.value)} />

              <button className="btn btn-primary" style={{ marginTop: 14 }} disabled={!baseId || !name.trim() || (!domainId && !domainLabel.trim())} onClick={createInstance}>
                Create instance
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
