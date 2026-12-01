import React from 'react';
import {
  Home,
  MessageSquare,
  ListChecks,
  Boxes,
  PlusCircle,
  Gauge,
  Share2,
  HeartPulse,
  Sparkles,
  Library,
  Layers,
  Copy,
} from 'lucide-react';

const SECTIONS = [
  { items: [{ id: 'dashboard', label: 'Home', icon: Home }] },
  {
    title: 'Build',
    items: [
      { id: 'datasets', label: 'Datasets', icon: Library },
      { id: 'training', label: 'Train a base', icon: PlusCircle },
      { id: 'models', label: 'Models', icon: Boxes },
      { id: 'instances', label: 'Instances', icon: Copy },
      { id: 'domains', label: 'Domains', icon: Layers },
    ],
  },
  {
    title: 'Try',
    items: [
      { id: 'chat', label: 'Chat', icon: MessageSquare },
      { id: 'agent', label: 'Tasks', icon: ListChecks },
    ],
  },
  {
    title: 'Manage',
    items: [
      { id: 'resources', label: 'Resources', icon: Gauge },
      { id: 'gateway', label: 'Connect', icon: Share2 },
      { id: 'benchmarks', label: 'Health', icon: HeartPulse },
    ],
  },
];

export default function Sidebar({ activeApp, setActiveApp, vitals }) {
  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div className="brand-icon">
          <Sparkles size={20} />
        </div>
        <div className="brand-info">
          <h1>Intelligence Hub</h1>
          <span>Your model workshop</span>
        </div>
      </div>

      <nav className="sidebar-nav">
        {SECTIONS.map((section, i) => (
          <React.Fragment key={section.title || i}>
            {section.title && <div className="nav-section-title">{section.title}</div>}
            {section.items.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  className={`nav-item ${activeApp === item.id ? 'active' : ''}`}
                  onClick={() => setActiveApp(item.id)}
                >
                  <Icon size={18} />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </React.Fragment>
        ))}
      </nav>

      <div className="sidebar-footer">
        <div className="system-pill">
          <span className="pulse-dot" />
          <span>{vitals?.cuda_available ? 'GPU ready' : 'Running on CPU'}</span>
        </div>
      </div>
    </aside>
  );
}
