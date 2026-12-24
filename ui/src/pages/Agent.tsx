import { useEffect, useState } from 'react';
import { api } from '../api';

import type { AgentRun as Run, ModelOption } from '../agent.generated';

const reasons: Record<string, string> = {
  ram_budget: 'Not enough free RAM',
  gpu_budget: 'Not enough free GPU memory',
  gpu_unavailable: 'GPU memory unavailable',
  ram_unavailable: 'RAM information unavailable',
  provider_timeout: 'Model server timed out',
  provider_unavailable: 'Model server offline',
  single_file_only: 'Only supports one file',
  time_budget: 'Exceeds project timeout',
  model_disabled: 'Disabled for this project',
  no_eligible_provider: 'Unavailable for this request',
};

export function modelLabel(option: ModelOption) {
  return option.available ? option.label : option.label + ' — ' + (reasons[option.reason ?? ''] ?? 'Unavailable');
}

export function Agent() {
  const [repo, setRepo] = useState('');
  const [instruction, setInstruction] = useState('');
  const [runs, setRuns] = useState<Run[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [memory, setMemory] = useState(false);
  const [current, setCurrent] = useState('');
  const [models, setModels] = useState<ModelOption[]>([]);
  const [model, setModel] = useState('');
  const [checking, setChecking] = useState(false);
  const [reload, setReload] = useState(0);
  const [modelError, setModelError] = useState('');
  const selected = models.find(item => item.id === (model || 'default'));
  const blocked = checking || !!modelError || !selected?.available;
  useEffect(() => {
    setModelError('');
    setChecking(!!repo);
    if (!repo) return;
    const abort = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const options = await api<ModelOption[]>('/agent/models?repo=' + encodeURIComponent(repo), { signal: abort.signal });
        if (!abort.signal.aborted) setModels(options);
      } catch {
        if (!abort.signal.aborted) setModelError('Cannot list models. Check the repository ID and agent configuration.');
      } finally {
        if (!abort.signal.aborted) setChecking(false);
      }
    }, 400);
    return () => { clearTimeout(timer); abort.abort(); };
  }, [repo, reload]);
  async function cancelCurrent() {
    try {
      await api('/agent/runs/' + current + '/cancel', {method: 'POST', body: JSON.stringify({repo})});
      setRuns(await api<Run[]>('/agent/runs?repo=' + encodeURIComponent(repo)));
    } catch (e) { setError(String(e)); }
  }
  async function request(action: string, run?: Run) {
    setBusy(true);
    setError('');
    try {
      const path = '/agent/runs';
      if (action !== 'list') {
        const id = run?.id ?? crypto.randomUUID();
        if (action === 'plan' || action === 'verify') setCurrent(id);
        const url = run ? path + '/' + id + '/' + action : path;
        await api<Run>(url, { method: 'POST', body: JSON.stringify(run
          ? { repo, base: run.base, digest: run.digest, instruction: action === 'repair' ? instruction : undefined,
              model: action === 'repair' ? model || undefined : undefined }
          : { repo, instruction, id, memory, model: model || undefined }) });
      }
      setRuns(await api<Run[]>(path + '?repo=' + encodeURIComponent(repo)));
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setError(reasons[message] ? reasons[message] + '. Refresh models or select another model.' : message);
    } finally {
      setBusy(false);
      setCurrent('');
    }
  }
  return <>
    <section className="card">
      <h2>Coding agent</h2>
      <p className="muted">Use a registered repository. Review every changed file before applying a patch.</p>
      <div className="row wrap">
        <input placeholder="Repository ID" aria-label="Repository ID" disabled={busy} value={repo}
          onChange={e => { setRepo(e.target.value); setRuns([]); setMemory(false); setInstruction(''); setError(''); setModels([]); setModel(''); }} />
        <button disabled={busy || !repo} onClick={() => request('list')}>Refresh runs</button>
      </div>
      <div className="row wrap">
        <label htmlFor="agent-model">Coding model</label>
        <select id="agent-model" className="model-select" value={model} disabled={busy || checking || !models.length}
          onChange={event => { setModel(event.target.value); setError(''); }}>
          <option value="">Project routing{models.length ? ' · ' + models[0].label : ''}</option>
          {model && !selected && <option value={model} disabled>Selection unavailable</option>}
          {models.map(item => <option key={item.id} value={item.id} disabled={!item.available}>{modelLabel(item)}</option>)}
        </select>
        <button disabled={busy || checking || !repo} onClick={() => setReload(value => value + 1)}>Refresh models</button>
      </div>
      <p className="small muted" role="status">{checking ? 'Checking local models…' : modelError ||
        (!repo ? 'Enter a repository ID to see its models.' : !selected ? 'Choose an available model.' :
          !selected.available ? modelLabel(selected) :
          model ? 'Local only · ' + selected.model : 'New runs follow project policy. Repairs keep the previous selection.')}</p>
      <textarea aria-label="Instruction" placeholder="Describe the change" value={instruction} onChange={e => setInstruction(e.target.value)} />
      <div className="row wrap">
        <button disabled={busy || blocked || !repo || !instruction.trim()} onClick={() => request('plan')}>Propose edit</button>
        <label><input type="checkbox" disabled={busy} checked={memory} onChange={e => setMemory(e.target.checked)} /> Use approved project memory</label>
        {current && <button onClick={cancelCurrent}>Cancel active run</button>}
      </div>
      {busy && <p role="status">Waiting for worker…</p>}
      {error && <p className="error" role="alert">{error}</p>}
    </section>
    {runs.length > 0 && <h3>Run history</h3>}
    {runs.map(run => <section className="card" key={run.id}>
      <h3>{run.state} · {run.id}</h3>
      {run.retryOf && <p>Repair of {run.retryOf}</p>}
      {run.route && <p>{run.route.model} · {run.route.reason} · Revision {run.route.revision}
        {run.route.coreRevision && <> · Core {run.route.coreRevision}</>}</p>}
      {run.route?.teacherUnavailable && <p>Teacher unavailable ({run.route.teacherUnavailable}). Local model selected.</p>}
      {run.metrics && <p>{run.metrics.seconds}s {run.metrics.tokens && <>· {run.metrics.tokens} tokens</>}</p>}
      {run.files && <p>Context files {run.files.join(', ')}</p>}
      {run.plan && <details><summary>Model plan</summary><p>{run.plan}</p></details>}
      {run.diff && <details open={run.state === 'verified'}><summary>Review patch</summary><pre>{run.diff}</pre></details>}
      {!!run.omittedChanges && <p>{run.omittedChanges} working tree entries excluded from this run.</p>}
      {run.verificationError && <p role="alert" className="error">{run.verificationError}</p>}
      {run.verification && <p className="muted">{run.verification}</p>}
      <p className="small">Base {run.base} · Patch {run.digest}</p>
      {!!run.sources?.length && <p>Memory sources {run.sources.join(', ')}</p>}
      {run.checks && <p>Baseline {run.baseline ? 'passed' : 'failed'} · Candidate {run.checks.filter(Boolean).length}/{run.checks.length} passed</p>}
      <div className="row">
        {run.state === 'proposed' && <button disabled={busy} onClick={() => request('verify', run)}>Verify in Docker</button>}
        {run.state === 'rejected' && !run.retryOf && <button disabled={busy || checking || !!modelError || !models.find(m => m.id === (model || run.model || 'default'))?.available || !instruction.trim()} onClick={() => request('repair', run)}>Repair with current instruction</button>}
        {run.state === 'verified' && <button disabled={busy} onClick={() => request('approve', run)}>Approve and apply this diff</button>}
        {['planning','proposed','verifying','verified'].includes(run.state) && <button disabled={busy} onClick={() => request('cancel', run)}>Cancel run</button>}
      </div>
    </section>)}
  </>;
}
