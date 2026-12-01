import React, { useEffect, useRef, useState } from 'react';
import { Send } from 'lucide-react';
import { ask } from './shared';

const STARTERS = ['Write a short hello function', 'What can you do?'];

export default function ChatMode({ target, temperature, maxTokens }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const endRef = useRef(null);

  // A conversation belongs to one model, so switching models starts a new one.
  useEffect(() => {
    setMessages([]);
  }, [target]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const send = async (text) => {
    const query = (text ?? input).trim();
    if (!query || loading || !target) return;
    const next = [...messages, { role: 'user', content: query }];
    setMessages(next);
    setInput('');
    setLoading(true);
    try {
      const history = next
        .filter((m) => !m.error)
        .slice(0, -1)
        .map(({ role, content }) => ({ role, content }));
      const data = await ask({ message: query, model: target, history, temperature, maxTokens });
      setMessages((prev) => [...prev, { role: 'assistant', content: data.content, model: data.model_used, latency: data.latency_sec }]);
    } catch (e) {
      setMessages((prev) => [...prev, { role: 'assistant', content: e.message, error: true }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="card-panel" style={{ minHeight: 300, maxHeight: '52vh', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 12 }}>
        {messages.length === 0 && !loading && (
          <p className="hint">Send a message to start a conversation with the model you picked above.</p>
        )}
        {messages.map((m, idx) => (
          <div key={idx} style={{ alignSelf: m.role === 'user' ? 'flex-end' : 'flex-start', maxWidth: '88%' }}>
            <div
              className="card-panel"
              style={{
                padding: 12,
                background: m.role === 'user' ? 'rgba(37, 99, 235, 0.35)' : undefined,
                borderColor: m.error ? 'rgba(244, 63, 94, 0.45)' : undefined,
              }}
            >
              <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.5 }}>{m.content}</div>
              {m.role !== 'user' && m.model && (
                <div className="hint" style={{ marginTop: 8 }}>{m.model}{m.latency ? ` · ${m.latency}s` : ''}</div>
              )}
            </div>
          </div>
        ))}
        {loading && <div className="hint">Answering… the first reply can take a few seconds while the model loads.</div>}
        <div ref={endRef} />
      </div>

      {messages.length === 0 && (
        <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
          {STARTERS.map((p) => (
            <button key={p} className="btn btn-secondary" onClick={() => send(p)} disabled={loading}>{p}</button>
          ))}
        </div>
      )}

      <div className="card-panel" style={{ marginTop: 10, padding: 10, display: 'flex', gap: 8 }}>
        <input
          className="form-input"
          style={{ border: 'none', background: 'transparent' }}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && send()}
          placeholder="Type a message"
        />
        <button className="btn btn-primary" disabled={loading || !input.trim()} onClick={() => send()} title="Send">
          <Send size={16} />
        </button>
        {messages.length > 0 && (
          <button className="btn btn-secondary" onClick={() => setMessages([])}>New chat</button>
        )}
      </div>
    </div>
  );
}
