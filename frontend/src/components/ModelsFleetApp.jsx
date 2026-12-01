import React, { useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';

export default function ModelsFleetApp({
  activeModel,
  loadedModels = [],
  onSelectModel,
  onContinueTrain,
  onCreateInstance,
  onRefresh,
}) {
  const [ready, setReady] = useState(false);
  const [models, setModels] = useState([]);
  const [baseInfo, setBaseInfo] = useState({});
  const [loaded, setLoaded] = useState(loadedModels);
  const [tab, setTab] = useState('yours');
  const [busy, setBusy] = useState('');
  const [notice, setNotice] = useState(null);
  const [hfId, setHfId] = useState('Qwen/Qwen2.5-0.5B-Instruct');
  const [ollamaName, setOllamaName] = useState('qwen2.5:0.5b');
  const [ollamaHost, setOllamaHost] = useState('http://127.0.0.1:11434');
  const [ollamaProbe, setOllamaProbe] = useState(null);

  const loadCatalog = async () => {
    const res = await fetch('/api/models/list');
    if (!res.ok) return;
    const data = await res.json();
    const baseRes = await fetch('/api/instances/bases');
    const baseData = baseRes.ok ? await baseRes.json() : { bases: [] };
    setBaseInfo(Object.fromEntries((baseData.bases || []).map((b) => [b.id, b])));
    setModels(data.models || []);
    setLoaded(data.loaded_models || []);
    setReady(true);
    if (data.active_model) onSelectModel?.(data.active_model);
  };

  const baseAction = async (id, action, okText) => {
    try {
      await post(`/api/instances/bases/${encodeURIComponent(id)}/${action}`, {});
      flash('success', okText);
      await loadCatalog();
      onRefresh?.();
    } catch (e) {
      flash('error', e.message);
    }
  };

  const verifyBase = async (id) => {
    const res = await fetch(`/api/instances/bases/${encodeURIComponent(id)}/verify`);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) return flash('error', typeof data.detail === 'string' ? data.detail : 'Could not check.');
    flash(
      data.intact ? 'success' : 'error',
      data.intact ? `${id} is unchanged since it was locked.` : `${id} no longer matches the weights recorded when it was locked.`,
    );
  };

  useEffect(() => {
    loadCatalog();
  }, []);

  const flash = (type, text) => {
    setNotice({ type, text });
    setTimeout(() => setNotice(null), 4500);
  };

  const post = async (url, body) => {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Something went wrong');
    return data;
  };

  const handleLoad = async (id) => {
    setBusy(id);
    try {
      await post('/api/models/load', { model_name: id, activate: true });
      flash('success', `${id} is now the model you are using.`);
      await loadCatalog();
      onRefresh?.();
    } catch (e) {
      flash('error', e.message);
    } finally {
      setBusy('');
    }
  };

  const handleUnload = async (id) => {
    try {
      await post('/api/models/unload', { model_name: id });
      await loadCatalog();
      onRefresh?.();
    } catch (e) {
      flash('error', e.message);
    }
  };

  const handleDelete = async (id) => {
    if (!window.confirm(`Remove ${id} from your library?`)) return;
    const res = await fetch(`/api/models/${encodeURIComponent(id)}`, { method: 'DELETE' });
    if (!res.ok) {
      flash('error', 'Could not remove that model.');
      return;
    }
    await loadCatalog();
    onRefresh?.();
  };

  const kindLabel = (m) => {
    if (m.provider === 'local' && m.role === 'instance') {
      return `Instance of ${m.instance?.base_id || 'a base'} · ${m.instance?.domain_label || 'no domain'}`;
    }
    if (m.provider === 'local') return 'Base · trained here';
    if (m.provider === 'huggingface') return 'Hugging Face';
    if (m.provider === 'ollama') return 'Ollama';
    return m.provider;
  };

  return (
    <div>
      {notice && <div className={`notice ${notice.type}`}>{notice.text}</div>}

      <div className="soft-tabs" style={{ justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', gap: 8 }}>
          {[
            ['yours', `Your models (${models.length})`],
            ['add', 'Add a model'],
          ].map(([id, label]) => (
            <button key={id} className={`btn ${tab === id ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </div>
        <button className="btn btn-secondary" onClick={loadCatalog}><RefreshCw size={14} /> Refresh</button>
      </div>

      {tab === 'yours' && (
        <div className="model-grid">
          {models.map((m) => {
            const isActive = m.id === activeModel || m.is_active;
            const isLoaded = m.is_loaded || loaded.some((x) => x.id === m.id);
            const isBase = m.provider === 'local' && m.role !== 'instance';
            const info = baseInfo[m.id];
            return (
              <div key={m.id} className="card-panel">
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                  <div>
                    <h3>{m.name}</h3>
                    <div className="hint">{kindLabel(m)}</div>
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
                    {isBase && (m.locked ? <span className="chip on">Locked</span> : <span className="chip">Open</span>)}
                    {isActive && <span className="chip on">In use</span>}
                  </div>
                </div>
                <div className="hint" style={{ margin: '12px 0' }}>
                  {isLoaded ? 'Ready in memory' : 'Saved on disk'}
                  {isBase ? ` · ${info?.instance_count ?? 0} instance(s)` : ''}
                  {m.val_perplexity ? ` · fit score ${Number(m.val_perplexity).toFixed(2)} (lower is better)` : ''}
                </div>
                {isBase && info && !info.can_replicate && <p className="hint" style={{ marginBottom: 10 }}>{info.reason}</p>}
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  {!isActive && (
                    <button className="btn btn-primary" disabled={busy === m.id} onClick={() => handleLoad(m.id)}>
                      Use this
                    </button>
                  )}
                  {isLoaded && (
                    <button className="btn btn-secondary" title="Free the memory this model uses" onClick={() => handleUnload(m.id)}>Unload</button>
                  )}
                  {isBase && info?.can_replicate && (
                    <button className="btn btn-secondary" onClick={() => onCreateInstance?.(m.id)}>Make an instance</button>
                  )}
                  {isBase && (
                    <button className="btn btn-secondary" title="Continue training into a new base; this one stays as it is" onClick={() => onContinueTrain?.(m.id)}>Train more</button>
                  )}
                  {isBase && !m.locked && (
                    <button className="btn btn-secondary" title="Freeze the weights so instances can rely on them" onClick={() => baseAction(m.id, 'lock', `${m.id} is locked.`)}>Lock</button>
                  )}
                  {isBase && m.locked && (
                    <>
                      <button className="btn btn-secondary" onClick={() => verifyBase(m.id)}>Check it is unchanged</button>
                      <button
                        className="btn btn-secondary"
                        disabled={(info?.instance_count ?? 0) > 0}
                        title={(info?.instance_count ?? 0) > 0 ? 'Instances depend on this base' : 'Allow changes to this base again'}
                        onClick={() => baseAction(m.id, 'unlock', `${m.id} is unlocked.`)}
                      >
                        Unlock
                      </button>
                    </>
                  )}
                  <button className="btn btn-secondary" onClick={() => handleDelete(m.id)}>Delete</button>
                </div>
              </div>
            );
          })}
          {ready && models.length === 0 && (
            <div className="card-panel empty-state" style={{ gridColumn: '1 / -1' }}>
              <p>No models yet. Train one, or open Add a model.</p>
            </div>
          )}
        </div>
      )}

      {tab === 'add' && (
        <div className="action-grid">
          <div className="card-panel">
            <h3>From Hugging Face</h3>
            <p className="hint" style={{ margin: '8px 0 12px' }}>
              Paste a model name from the Hub. It is added to your library. Load it when you want it in memory.
            </p>
            <label className="field-label">Model name</label>
            <input className="form-input" value={hfId} onChange={(e) => setHfId(e.target.value)} />
            <button className="btn btn-primary" style={{ marginTop: 12 }} disabled={busy === 'hf'} onClick={async () => {
              setBusy('hf');
              try {
                const data = await post('/api/models/import/huggingface', { model_id: hfId, load_now: false });
                flash('success', `${data.model.id} was added. Open Your models and click Use this.`);
                await loadCatalog();
                setTab('yours');
              } catch (e) {
                flash('error', e.message);
              } finally {
                setBusy('');
              }
            }}>
              Add to library
            </button>
          </div>
          <div className="card-panel">
            <h3>From Ollama on this computer</h3>
            <p className="hint" style={{ margin: '8px 0 12px' }}>
              Ollama must already be running. Check the connection, then add a model you have pulled.
            </p>
            <label className="field-label">Ollama address</label>
            <input className="form-input" value={ollamaHost} onChange={(e) => setOllamaHost(e.target.value)} />
            <label className="field-label">Model tag</label>
            <input className="form-input" value={ollamaName} onChange={(e) => setOllamaName(e.target.value)} />
            <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
              <button className="btn btn-secondary" onClick={async () => {
                const res = await fetch(`/api/models/providers/ollama?host=${encodeURIComponent(ollamaHost)}`);
                setOllamaProbe(await res.json());
              }}>Check</button>
              <button className="btn btn-primary" disabled={busy === 'ollama'} onClick={async () => {
                setBusy('ollama');
                try {
                  const data = await post('/api/models/import/ollama', { model_name: ollamaName, host: ollamaHost, load_now: true });
                  flash('success', `${data.model.name} is ready to use.`);
                  await loadCatalog();
                  onRefresh?.();
                  setTab('yours');
                } catch (e) {
                  flash('error', e.message);
                } finally {
                  setBusy('');
                }
              }}>Add and use</button>
            </div>
            {ollamaProbe && (
              <p className="hint" style={{ marginTop: 10 }}>
                {ollamaProbe.ok
                  ? `Connected. Available: ${(ollamaProbe.models || []).join(', ') || 'none listed'}`
                  : `Could not reach Ollama. ${ollamaProbe.error || ''}`}
              </p>
            )}
          </div>
        </div>
      )}

    </div>
  );
}
