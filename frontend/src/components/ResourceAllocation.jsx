import React, { useEffect, useState } from 'react';

export const DEFAULT_ALLOCATION = {
  device: 'auto',
  cpuThreads: '',
  gpuShare: '',
  mixedPrecision: 'auto',
  batchSize: 16,
};

/** Turn the form state into the fields the trainer API expects. */
export function allocationPayload(a) {
  return {
    device: a.device,
    cpu_threads: a.cpuThreads === '' ? null : Number(a.cpuThreads),
    gpu_memory_fraction: a.gpuShare === '' ? null : Number(a.gpuShare) / 100,
    mixed_precision: a.mixedPrecision === 'auto' ? null : a.mixedPrecision === 'on',
    batch_size: Number(a.batchSize) || 16,
  };
}

export default function ResourceAllocation({ value, onChange, disabled }) {
  const [options, setOptions] = useState(null);

  useEffect(() => {
    fetch('/api/resources/allocation')
      .then((r) => r.json())
      .then(setOptions)
      .catch(() => {});
  }, []);

  const set = (patch) => onChange({ ...value, ...patch });
  const cuda = options?.cuda_available;

  return (
    <div className="card-panel" style={{ background: 'transparent' }}>
      <h3 style={{ fontSize: '0.95rem', marginBottom: 6 }}>Resources for this job</h3>
      <p className="hint" style={{ marginBottom: 10 }}>
        {options
          ? `${options.device_name} · ${options.cpu_count} CPU threads${cuda ? ` · ${Math.round(options.vram_total_mb)} MB GPU memory` : ' · no GPU found'}`
          : 'Reading this computer…'}
        {' '}Leave a field empty to use the default.
      </p>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
        <div>
          <label className="field-label">Run on</label>
          <select className="form-select" disabled={disabled} value={value.device} onChange={(e) => set({ device: e.target.value })}>
            <option value="auto">Automatic</option>
            <option value="cpu">CPU</option>
            {cuda && <option value="cuda">GPU</option>}
          </select>
        </div>
        <div>
          <label className="field-label">Batch size</label>
          <input className="form-input" type="number" min={1} disabled={disabled} value={value.batchSize} onChange={(e) => set({ batchSize: e.target.value })} />
        </div>
        <div>
          <label className="field-label">CPU threads (max {options?.cpu_count ?? '…'})</label>
          <input
            className="form-input"
            type="number"
            min={1}
            max={options?.cpu_count || undefined}
            placeholder={options ? String(options.defaults.cpu_threads) : ''}
            disabled={disabled}
            value={value.cpuThreads}
            onChange={(e) => set({ cpuThreads: e.target.value })}
          />
        </div>
        {cuda && (
          <div>
            <label className="field-label">GPU memory share (%)</label>
            <input
              className="form-input"
              type="number"
              min={10}
              max={100}
              placeholder="100"
              disabled={disabled || value.device === 'cpu'}
              value={value.gpuShare}
              onChange={(e) => set({ gpuShare: e.target.value })}
            />
          </div>
        )}
        {cuda && (
          <div>
            <label className="field-label">Faster maths (mixed precision)</label>
            <select className="form-select" disabled={disabled || value.device === 'cpu'} value={value.mixedPrecision} onChange={(e) => set({ mixedPrecision: e.target.value })}>
              <option value="auto">Automatic</option>
              <option value="on">On</option>
              <option value="off">Off</option>
            </select>
          </div>
        )}
      </div>
    </div>
  );
}
