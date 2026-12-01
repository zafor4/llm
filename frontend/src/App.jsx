import React, { useState, useEffect, useCallback } from 'react';
import Sidebar from './components/Sidebar';
import DashboardApp from './components/DashboardApp';
import ChatbotApp from './components/ChatbotApp';
import CodingAgentApp from './components/CodingAgentApp';
import TrainingStudioApp from './components/TrainingStudioApp';
import ModelsFleetApp from './components/ModelsFleetApp';
import BenchmarksApp from './components/BenchmarksApp';
import ApiGatewayApp from './components/ApiGatewayApp';
import ResourcesApp from './components/ResourcesApp';
import DatasetsApp from './components/DatasetsApp';
import DomainsApp from './components/DomainsApp';
import InstancesApp from './components/InstancesApp';
import './App.css';

export default function App() {
  const [activeApp, setActiveApp] = useState('dashboard');
  const [vitals, setVitals] = useState({});
  const [activeModel, setActiveModel] = useState(null);
  const [modelsList, setModelsList] = useState([]);
  const [loadedModels, setLoadedModels] = useState([]);
  const [continueTarget, setContinueTarget] = useState(null);
  const [trainDatasetId, setTrainDatasetId] = useState(null);
  const [instanceBase, setInstanceBase] = useState(null);

  const fetchVitals = useCallback(async () => {
    try {
      const res = await fetch('/api/dashboard/vitals');
      if (!res.ok) return;
      const data = await res.json();
      setVitals(data);
      if (data.active_model || data.active_checkpoint) {
        setActiveModel(data.active_model || data.active_checkpoint);
      }
    } catch {
      /* offline */
    }
  }, []);

  const fetchModels = useCallback(async () => {
    try {
      const res = await fetch('/api/models/list');
      if (!res.ok) return;
      const data = await res.json();
      setModelsList(data.models || []);
      setLoadedModels(data.loaded_models || []);
      if (data.active_model) setActiveModel(data.active_model);
    } catch {
      /* offline */
    }
  }, []);

  const clearInstanceBase = useCallback(() => setInstanceBase(null), []);

  const refreshHub = useCallback(() => {
    fetchVitals();
    fetchModels();
  }, [fetchVitals, fetchModels]);

  useEffect(() => {
    refreshHub();
    const interval = setInterval(fetchVitals, 5000);
    return () => clearInterval(interval);
  }, [refreshHub, fetchVitals]);

  const titles = {
    dashboard: ['Home', 'Your workspace at a glance.'],
    datasets: ['Datasets', 'Training data you can reuse for any model. Add a file, a folder, or pasted text.'],
    training: ['Train a base', 'Create a base model from scratch, or keep training one you already have.'],
    models: ['Models', 'Pick the model you are using, or add one from Hugging Face or Ollama.'],
    instances: ['Instances', 'A base stays untouched. An instance is a copy of it specialized for one domain, with versions you can roll back.'],
    domains: ['Domains', 'A field with its tools and practice tasks. Measure models in it and turn good runs into training data.'],
    chat: ['Chat', 'Talk to the model you are using.'],
    agent: ['Tasks', 'Watch an agent work through a practice job.'],
    resources: ['Resources', 'Watch this computer and free memory.'],
    gateway: ['Connect', 'Let other apps use your models.'],
    benchmarks: ['Health', 'Recorded results and a quick check that everything works.'],
  };

  return (
    <div className="app-shell">
      <Sidebar
        activeApp={activeApp}
        setActiveApp={setActiveApp}
        vitals={vitals}
      />

      <main className="main-viewport">
        <header className="top-app-bar">
          <div>
            <h2 style={{ fontFamily: 'var(--font-display)', fontSize: '1.15rem' }}>
              {titles[activeApp]?.[0] || 'Hub'}
            </h2>
            <p className="hint">{titles[activeApp]?.[1]}</p>
          </div>
          <button className="btn btn-secondary" title="Chat, Tasks and Connect use this model" onClick={() => setActiveApp('models')}>
            Using: {activeModel || (Object.keys(vitals).length ? 'no model' : '…')} · change
          </button>
        </header>

        <section className="app-content-view">
          {activeApp === 'dashboard' && (
            <DashboardApp
              vitals={vitals}
              setActiveApp={setActiveApp}
              onRefresh={refreshHub}
            />
          )}
          {activeApp === 'chat' && (
            <ChatbotApp
              activeModel={activeModel}
              modelsList={modelsList}
              setActiveModel={setActiveModel}
              onRefresh={refreshHub}
            />
          )}
          {activeApp === 'agent' && (
            <CodingAgentApp activeModel={activeModel} modelsList={modelsList} />
          )}
          {activeApp === 'training' && (
            <TrainingStudioApp
              modelsList={modelsList}
              continueTarget={continueTarget}
              datasetTarget={trainDatasetId}
              onNeedDataset={() => setActiveApp('datasets')}
              onModelTrained={refreshHub}
            />
          )}
          {activeApp === 'datasets' && (
            <DatasetsApp
              onUseForTraining={(id) => {
                setTrainDatasetId(id);
                setActiveApp('training');
              }}
            />
          )}
          {activeApp === 'instances' && (
            <InstancesApp
              preselectBase={instanceBase}
              onBaseConsumed={clearInstanceBase}
              onSelectModel={(m) => {
                setActiveModel(m);
                refreshHub();
              }}
              onRefresh={refreshHub}
              onNeedDataset={() => setActiveApp('datasets')}
              onGoDomains={() => setActiveApp('domains')}
            />
          )}
          {activeApp === 'domains' && (
            <DomainsApp
              modelsList={modelsList}
              onUseForTraining={(id) => {
                setTrainDatasetId(id);
                setActiveApp('training');
              }}
            />
          )}
          {activeApp === 'models' && (
            <ModelsFleetApp
              activeModel={activeModel}
              loadedModels={loadedModels}
              onSelectModel={(m) => {
                setActiveModel(m);
                refreshHub();
              }}
              onCreateInstance={(id) => {
                setInstanceBase(id);
                setActiveApp('instances');
              }}
              onContinueTrain={(id) => {
                setContinueTarget(id);
                setActiveApp('training');
              }}
              onRefresh={refreshHub}
            />
          )}
          {activeApp === 'resources' && (
            <ResourcesApp
              onRefresh={refreshHub}
              onSelectModel={(m) => {
                setActiveModel(m);
                refreshHub();
              }}
            />
          )}
          {activeApp === 'gateway' && <ApiGatewayApp activeModel={activeModel} />}
          {activeApp === 'benchmarks' && <BenchmarksApp />}
        </section>
      </main>
    </div>
  );
}
