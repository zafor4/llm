import React, { useMemo, useState } from 'react';

const SECTOR_LABELS = {
  general: 'General',
  language: 'Language',
  code: 'Code',
  chat: 'Conversation',
  agent: 'Agent traces',
};

/** Pick one or more datasets. `selected` is a list of dataset ids. */
export default function DatasetPicker({ datasets = [], selected = [], onChange, onNeedDataset, disabled }) {
  const [sector, setSector] = useState('all');
  const sectors = useMemo(() => ['all', ...Array.from(new Set(datasets.map((d) => d.sector)))], [datasets]);
  const shown = datasets.filter((d) => sector === 'all' || d.sector === sector);
  const total = datasets.filter((d) => selected.includes(d.id)).reduce((n, d) => n + (d.sample_count || 0), 0);

  const toggle = (id) => {
    onChange(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);
  };

  return (
    <div>
      <div className="soft-tabs" style={{ marginBottom: 8 }}>
        {sectors.map((s) => (
          <button key={s} type="button" className={`btn ${sector === s ? 'btn-primary' : 'btn-secondary'}`} onClick={() => setSector(s)}>
            {s === 'all' ? 'All' : SECTOR_LABELS[s] || s}
          </button>
        ))}
      </div>
      <div style={{ maxHeight: 190, overflowY: 'auto', border: '1px solid var(--border-subtle)', borderRadius: 8, padding: '4px 10px' }}>
        {shown.map((d) => (
          <label key={d.id} style={{ display: 'flex', gap: 8, alignItems: 'center', padding: '6px 0', cursor: disabled ? 'default' : 'pointer' }}>
            <input type="checkbox" disabled={disabled} checked={selected.includes(d.id)} onChange={() => toggle(d.id)} />
            <span>
              {d.name} <span className="hint">· {SECTOR_LABELS[d.sector] || d.sector} · {d.sample_count} samples</span>
            </span>
          </label>
        ))}
        {shown.length === 0 && <p className="hint" style={{ padding: '8px 0' }}>No datasets here yet.</p>}
      </div>
      <p className="hint" style={{ marginTop: 6 }}>
        {selected.length
          ? `${selected.length} selected · ${total} samples blended together.`
          : 'Pick at least one. Several datasets are blended into one training set.'}
        {onNeedDataset && (
          <>
            {' '}
            <button type="button" className="btn btn-secondary" style={{ marginLeft: 6 }} onClick={onNeedDataset}>
              Include another dataset
            </button>
          </>
        )}
      </p>
    </div>
  );
}
