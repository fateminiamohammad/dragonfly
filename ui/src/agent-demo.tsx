import { DashboardLinks } from './DashboardLinks';
﻿import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import type { AgentRun, ModelOption } from './agent.generated';
import './agent-demo.css';
import { Benchmark } from './Benchmark';

const instruction = 'Fix addition. Replace a - b with a + b.';
const reasons: Record<string, string> = {
  ram_budget: 'Not enough free system memory',
  gpu_budget: 'Not enough free GPU memory',
  no_eligible_provider: 'Check that this model is available in LM Studio.',
  provider_unavailable: 'Start the LM Studio server on port 1234, then refresh.',
  provider_timeout: 'The model timed out. Try the smaller model.',
  invalid_provider: 'Check the local model settings.',
  model_loading: 'Another model is loading. Refresh models in a moment.',
  model_not_installed: 'Model missing from the LM Studio library.',
  model_load_failed: 'LM Studio could not load this model. Check free memory and try the smaller model.',
  model_not_loaded: 'LM Studio has not confirmed the load. Refresh models before retrying.',
};

async function session() {
  const response = await fetch('/api/demo/session', { method: 'POST', redirect: 'error' });
  if (!response.ok) throw Error('Cannot start a local session.');
  const { token } = await response.json();
  return async <T,>(path: string, body?: object): Promise<T> => {
    const response = await fetch('/api/agent/' + path + (body ? '' : '?repo=demo'), {
      headers: { 'content-type': 'application/json', authorization: 'Bearer ' + token },
      method: body ? 'POST' : 'GET',
      body: body && JSON.stringify({ repo: 'demo', ...body }),
      redirect: 'error',
    });
    const value = await response.json();
    if (!response.ok) throw Error(reasons[value.message] || value.message || 'Agent request failed.');
    return value;
  };
}

function Demo() {
  const [models, setModels] = useState<ModelOption[]>([]);
  const [model, setModel] = useState('default');
  const [runs, setRuns] = useState<AgentRun[]>([]);
  const [phase, setPhase] = useState('Checking local models');
  const [active, setActive] = useState('');
  const [error, setError] = useState('');
  const selected = models.find(m => m.id === model);
  const latest = runs.find(r => r.model === model);
  const refresh = async () => {
    setPhase('Checking local models');
    setError('');
    try {
      const api = await session();
      const [options, history] = await Promise.all([api<ModelOption[]>('models'), api<AgentRun[]>('runs')]);
      setModels(options);
      setRuns(history);
      setModel(current => options.some(m => m.id === current) ? current : options[0]?.id || '');
    } catch (e) { setError(String(e)); }
    finally { setPhase(''); }
  };
  useEffect(() => { void refresh(); }, []);

  async function run(loadOnly = false) {
    const id = crypto.randomUUID();
    setPhase('Checking model status');
    setError('');
    try {
      const api = await session();
      if (selected?.canLoad) {
        setPhase('Loading ' + selected.label + ' in LM Studio. This can take a minute');
        await api('models/load', { model });
        setModels(await api<ModelOption[]>('models'));
      }
      if (loadOnly) return;
      setPhase('Requesting a patch');
      setActive(id);
      let result = await api<AgentRun>('runs', { model, instruction, id });
      setRuns(previous => [result, ...previous]);
      if (result.state !== 'proposed') return;
      setPhase('Verifying in Docker');
      result = await api<AgentRun>('runs/' + id + '/verify', {});
      setRuns(previous => [result, ...previous.filter(r => r.id !== id)]);
    } catch (e) {
      try {
        const api = await session();
        setModels(await api<ModelOption[]>('models'));
        const history = await api<AgentRun[]>('runs');
        setRuns(history);
        if (history.some(r => r.id === id && r.state === 'cancelled')) return;
      } catch { /* Keep the original failure visible. */ }
      setError(e instanceof Error ? e.message : String(e));
    } finally { setActive(''); setPhase(''); }
  }

  async function cancel() {
    try {
      const api = await session();
      await api('runs/' + active + '/cancel', {});
    } catch (e) { setError(String(e)); }
  }
  return <>
    <header><div><svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true">
      <path d="M16 14C11 3 2 3 2 8Q2 13 16 14M20 14C25 3 34 3 34 8Q34 13 20 14M16 17Q2 14 4 22T16 17M20 17Q34 14 32 22T20 17" fill="#7ee3bf"/>
      <path d="M18 12V31" stroke="white" strokeWidth="3" strokeLinecap="round"/><circle cx="18" cy="8" r="3" fill="white"/>
    </svg>Dragonfly <span>Local workspace</span><DashboardLinks current="Model test" /></div></header>
    <main>
      <div className="intro"><div><h1>Test a coding model</h1>
        <p>Compare local models on the same Python bug. Changes stay in a temporary repository.</p></div>
        <button disabled={!!phase} onClick={refresh}>Refresh models</button>
      </div>
      <div className="choices" role="group" aria-label="Coding model">
        {models.map(m => <button key={m.id} aria-pressed={model === m.id} disabled={!!phase || !m.available}
          onClick={() => { setModel(m.id); setError(''); }}>
          <i aria-hidden="true"/><span><strong>{m.label}</strong>
          <small>{m.available ? m.model : reasons[m.reason || ''] || 'Unavailable'}</small>
          {m.available && m.loaded !== undefined && <small className={m.loaded ? 'resident' : ''}>{m.loaded ? 'Loaded in LM Studio' : 'Installed · Not loaded'}</small>}</span>
        </button>)}
      </div>
      {selected?.canLoad && !selected.loaded && <div className="load-model">
        <span>Load the selected model now or start the test to load it automatically.</span>
        <button disabled={!!phase} onClick={() => run(true)}>Load model</button>
      </div>}
      {phase && <p role="status">{phase}…</p>}
      {error && <p role="alert">{error}</p>}
      <section>
        <div className="bar"><strong>solution.py</strong><span>Python · Read only</span></div>
        <pre><code><span className="line">1</span><b>def</b> add(a, b): <b>return</b> a <mark>-</mark> b</code></pre>
        <div className="task"><div><strong>Fix the addition function</strong>
          <p>Run the original code once and the proposed fix twice in isolated Docker containers.</p></div>
          {active ? <button onClick={cancel}>Cancel run</button> :
            <button className="primary" disabled={!!phase || !selected?.available} onClick={() => run()}>Run test →</button>}
        </div>
      </section>
      {latest?.diff && <section><div className="bar"><strong>Proposed patch</strong><span>{latest.state}</span></div>
        <pre>{latest.diff.split('\n').filter(line => /^[+-][^+-]/.test(line)).map(line =>
          <div key={line} className={line.startsWith('+') ? 'plus' : 'minus'}>{line}</div>)}</pre>
      </section>}
      <h2>Recent tests</h2>
      <section className="table"><table>
        <thead><tr><th>Model</th><th>Inference</th><th>Original</th><th>Patch</th><th>Status</th></tr></thead>
        <tbody>{runs.slice(0,8).map(r => <tr key={r.id}>
          <td>{models.find(m => m.id === r.model)?.label || r.route?.model || r.model}</td>
          <td>{r.metrics ? r.metrics.seconds.toFixed(2) + ' s' : '—'}</td>
          <td>{r.baseline == null ? '—' : r.baseline ? 'Passed' : 'Failed'}</td>
          <td>{r.checks ? r.checks.filter(Boolean).length + ' / ' + r.checks.length : '—'}</td>
          <td><span className={r.state}>{r.state}</span></td>
        </tr>)}</tbody>
      </table>{!runs.length && <p>Select a model and run the test to see timing and verification results.</p>}</section>
    </main>
  </>;
}

const benchmarks = document.getElementById('benchmark-data') || new URLSearchParams(location.search).has('benchmarks');
document.title = benchmarks ? 'Benchmarks · Dragonfly' : 'Local model test · Dragonfly';
createRoot(document.getElementById('root')!).render(benchmarks ? <Benchmark /> : <Demo />);
