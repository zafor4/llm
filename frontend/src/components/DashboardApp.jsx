import React from 'react';
import { Check, Library, PlusCircle, Copy } from 'lucide-react';
import SampleWorkspace from './SampleWorkspace';

function plural(n, one, many) {
  return `${n} ${n === 1 ? one : many}`;
}

export default function DashboardApp({ vitals, setActiveApp, onRefresh }) {
  if (vitals.datasets_count === undefined) return <p className="hint">Loading your workspace…</p>;

  const datasets = vitals.datasets_count ?? 0;
  const bases = vitals.bases_count ?? 0;
  const instances = vitals.instances_count ?? 0;
  const training = vitals.training_status === 'TRAINING';

  const steps = [
    {
      id: 'datasets',
      icon: Library,
      title: 'Datasets',
      done: datasets > 0,
      count: plural(datasets, 'dataset', 'datasets'),
      text: 'The text your models learn from. Add it once and reuse it for any training.',
      action: datasets > 0 ? 'Open datasets' : 'Add a dataset',
    },
    {
      id: 'training',
      icon: PlusCircle,
      title: 'Base models',
      done: bases > 0,
      count: plural(bases, 'base', 'bases'),
      text: 'A base is trained once and kept stable. Everything else is copied from it.',
      action: bases > 0 ? 'Train another' : 'Train a base',
    },
    {
      id: 'instances',
      icon: Copy,
      title: 'Domain instances',
      done: instances > 0,
      count: plural(instances, 'instance', 'instances'),
      text: 'A copy of a base, specialized for one field such as shop support or a course platform.',
      action: instances > 0 ? 'Open instances' : 'Make an instance',
    },
  ];
  const nextIndex = steps.findIndex((s) => !s.done);

  return (
    <div>
      {training && (
        <div className="notice success" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
          <span>A training job is running.</span>
          <button className="btn btn-secondary" onClick={() => setActiveApp('training')}>See progress</button>
        </div>
      )}

      <div className="step-grid">
        {steps.map((s, i) => {
          const Icon = s.icon;
          const isNext = i === nextIndex;
          return (
            <div key={s.id} className={`card-panel step-card ${isNext ? 'next' : ''}`}>
              <div className="step-head">
                <span className={`step-badge ${s.done ? 'done' : ''}`}>
                  {s.done ? <Check size={14} /> : <Icon size={14} />}
                </span>
                <span className="hint">Step {i + 1}{isNext ? ' · next' : ''}</span>
              </div>
              <h3>{s.title}</h3>
              <div className="step-count">{s.count}</div>
              <p className="hint">{s.text}</p>
              <button
                className={`btn ${isNext ? 'btn-primary' : 'btn-secondary'}`}
                style={{ marginTop: 'auto' }}
                onClick={() => setActiveApp(s.id)}
              >
                {s.action}
              </button>
            </div>
          );
        })}
      </div>

      <div style={{ marginTop: 24 }}>
        <SampleWorkspace onDone={onRefresh} />
      </div>
    </div>
  );
}
