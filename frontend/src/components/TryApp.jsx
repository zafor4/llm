import React, { useEffect, useState } from 'react';
import ChatMode from './try/ChatMode';
import CompleteMode from './try/CompleteMode';
import CompareMode from './try/CompareMode';
import DomainMode from './try/DomainMode';
import CodingAgentApp from './CodingAgentApp';
import { targetLabel } from './try/shared';

const MODES = [
  ['chat', 'Chat'],
  ['complete', 'Complete'],
  ['compare', 'Compare'],
  ['tasks', 'Practice tasks'],
  ['domain', 'Domain check'],
];

/**
 * Playground for any model or instance. The model picked here is only used for testing: the
 * active model (used by Connect and /v1) stays the same until you press "Make this the active model".
 */
export default function TryApp({ activeModel, modelsList, setActiveModel, onRefresh }) {
  const models = modelsList || [];
  const [target, setTarget] = useState('');
  const [mode, setMode] = useState('chat');
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(64);
  const [showSettings, setShowSettings] = useState(false);
  const [notice, setNotice] = useState(null);

  useEffect(() => {
    if (!target && activeModel) setTarget(activeModel);
  }, [activeModel, target]);

  useEffect(() => {
    if (models.length && target && !models.some((m) => m.id === target)) {
      setTarget(activeModel && models.some((m) => m.id === activeModel) ? activeModel : models[0].id);
    }
  }, [models, target, activeModel]);

  const chosen = models.find((m) => m.id === target);
  const instances = models.filter((m) => m.role === 'instance');
  const bases = models.filter((m) => m.provider === 'local' && m.role !== 'instance');
  const others = models.filter((m) => m.provider !== 'local');

  const useEverywhere = async () => {
    setNotice(null);
    const res = await fetch('/api/models/load', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_name: target, activate: true }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setNotice({ type: 'error', text: typeof data.detail === 'string' ? data.detail : 'Could not switch the model.' });
      return;
    }
    setActiveModel?.(target);
    setNotice({ type: 'success', text: `${chosen?.name || target} is now the active model. Connect and /v1 use it.` });
    onRefresh?.();
  };

  if (models.length === 0) {
    return (
      <div className="card-panel empty-state">
        <p>No models yet. Train a base on Train a base, or add one on Models, then come back to test it here.</p>
      </div>
    );
  }

  return (
    <div>
      {notice && <div className={`notice ${notice.type}`}>{notice.text}</div>}

      <div className="card-panel" style={{ marginBottom: 14 }}>
        <div style={{ display: 'flex', gap: 12, alignItems: 'flex-end', flexWrap: 'wrap' }}>
          <div style={{ flex: 1, minWidth: 260 }}>
            <label className="field-label">Model or instance to test</label>
            <select className="form-select" value={target} onChange={(e) => setTarget(e.target.value)}>
              {instances.length > 0 && (
                <optgroup label="Instances">
                  {instances.map((m) => <option key={m.id} value={m.id}>{targetLabel(m)}</option>)}
                </optgroup>
              )}
              {bases.length > 0 && (
                <optgroup label="Bases">
                  {bases.map((m) => <option key={m.id} value={m.id}>{targetLabel(m)}</option>)}
                </optgroup>
              )}
              {others.length > 0 && (
                <optgroup label="Hugging Face and Ollama">
                  {others.map((m) => <option key={m.id} value={m.id}>{targetLabel(m)}</option>)}
                </optgroup>
              )}
            </select>
          </div>
          <div className="hint" style={{ paddingBottom: 10, minWidth: 200 }}>
            {chosen?.is_loaded ? 'In memory, answers right away.' : 'Not in memory yet. It loads on the first answer.'}
            <br />
            Active model (Connect and /v1): <strong>{activeModel || 'none'}</strong>. Testing does not change it.
          </div>
          <div style={{ display: 'flex', gap: 8, paddingBottom: 2 }}>
            {target && target !== activeModel && (
              <button className="btn btn-secondary" onClick={useEverywhere}>Make this the active model</button>
            )}
            <button className="btn btn-secondary" onClick={() => setShowSettings(!showSettings)}>Options</button>
          </div>
        </div>

        {showSettings && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginTop: 14 }}>
            <div>
              <div className="field-label">Creativity {temperature.toFixed(1)}</div>
              <input type="range" min="0.1" max="1.5" step="0.1" value={temperature} onChange={(e) => setTemperature(+e.target.value)} style={{ width: '100%' }} />
            </div>
            <div>
              <div className="field-label">Reply length {maxTokens} tokens</div>
              <input type="range" min="16" max="256" step="8" value={maxTokens} onChange={(e) => setMaxTokens(+e.target.value)} style={{ width: '100%' }} />
            </div>
          </div>
        )}
      </div>

      <div className="soft-tabs">
        {MODES.map(([id, label]) => (
          <button key={id} className={`btn ${mode === id ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setMode(id)}>
            {label}
          </button>
        ))}
      </div>

      {mode === 'chat' && <ChatMode target={target} temperature={temperature} maxTokens={maxTokens} />}
      {mode === 'complete' && <CompleteMode target={target} temperature={temperature} maxTokens={maxTokens} />}
      {mode === 'compare' && <CompareMode target={target} models={models} temperature={temperature} maxTokens={maxTokens} />}
      {mode === 'tasks' && <CodingAgentApp target={target} />}
      {mode === 'domain' && <DomainMode target={target} models={models} />}
    </div>
  );
}
