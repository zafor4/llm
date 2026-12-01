/** Label for a model or instance in any picker on the Try page. */
export function targetLabel(m) {
  if (m.role === 'instance') return `${m.name} · instance of ${m.instance?.base_id || 'a base'}`;
  if (m.provider === 'local') return `${m.name} · base`;
  return `${m.name} · ${m.provider}`;
}

/** Ask one model for one reply. `raw` sends the text as-is, with no chat template. */
export async function ask({ message, model, raw = false, history = [], temperature, maxTokens }) {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, model, raw, history, temperature, max_tokens: maxTokens }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'The model could not answer.');
  return data;
}

export const pct = (v) => `${Math.round((Number(v) || 0) * 100)}%`;
