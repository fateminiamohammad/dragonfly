import { DashboardLinks } from './DashboardLinks';
import { useEffect, useState } from 'react';
import './benchmark.css';

export type Report = {
  suite: string;
  cases: { question: string; category: string; answer: string }[];
  runs: { model: string; seconds: number; answers: string[] }[];
  generated?: {code: number; repair: number; math: number; formatErrors: number}[];
};

const labels = ['Base', 'Adapter 1', 'Adapter 2'];
const categories = ['All', 'Python', 'Math', 'Reasoning'];
const percent = (n: number) => (n * 100).toFixed(1) + '%';
const points = (n: number) => (n > 0 ? '+' : '') + (n * 100).toFixed(1) + ' pp';

export function results(data: Report, category: string) {
  const rows = data.cases.map((c, i) => ({
    ...c, id: i + 1, answers: data.runs.map(r => r.answers[i]),
    correct: data.runs.map(r => r.answers[i] === c.answer),
  })).filter(c => category === 'All' || category === c.category);
  const counts = data.runs.map((_, i) => rows.filter(c => c.correct[i]).length);
  return { rows, counts };
}

export function Benchmark() {
  const [report, setReport] = useState<Report>();
  const [error, setError] = useState(false);
  const [category, setCategory] = useState('All');
  const [filter, setFilter] = useState('All answers');
  const [page, setPage] = useState(0);
  const [against, setAgainst] = useState(0);
  useEffect(() => {
    const embedded = document.getElementById('benchmark-data');
    const source = embedded ? Promise.resolve(new Response(embedded.textContent)) :
      fetch('/benchmark.json', { cache: 'no-store' });
    source.then(async response => {
      if (!response.ok) throw Error();
      const data: Report = await response.json();
      if (data.cases.length !== 500 || data.runs.length !== 3 ||
          data.runs.some(r => r.answers.length !== data.cases.length)) throw Error();
      setReport(data);
    }).catch(() => setError(true));
  }, []);
  const {rows, counts} = report ? results(report, category) : { rows: [], counts: [] };
  const delta = counts[2] - counts[against];
  const visible = rows.filter(r => filter === 'All answers' ||
    (filter === 'Gained' ? r.correct[2] && !r.correct[against] :
      filter === 'Lost' ? !r.correct[2] && r.correct[against] : !r.correct[2]));
  return <>
    <header><div>Dragonfly <span>Benchmarks</span><DashboardLinks current="Benchmarks" /></div></header>
    <main className="bench">
      <div className="intro"><div><h1>Gemma 4 12B benchmarks</h1>
        <p>Frozen NF4 base · 500 multiple-choice questions · 20 problem templates</p></div>
        <button onClick={() => location.reload()}>Refresh results</button></div>
      {!report ? <p role="status">{error ? 'No valid benchmark report yet. Publish a completed run and refresh.' : 'Loading results…'}</p> : <>
        <div className="filters">{categories.map(c => <button key={c} aria-pressed={category === c}
          onClick={() => { setCategory(c); setPage(0); }}>{c}</button>)}
          <label>Compare adapter 2 with <select value={against} onChange={e => {setAgainst(+e.target.value);setPage(0);}}>
            <option value="0">Base</option><option value="1">Adapter 1</option></select></label></div>
        <div className="stats">
          <section><small>Adapter 2 accuracy</small><strong>{percent(counts[2]/rows.length)}</strong>{counts[2]} of {rows.length} correct</section>
          <section><small>Change vs {labels[against]}</small><strong>{points(delta/rows.length)}</strong>{delta > 0 ? '+' : ''}{delta} correct answers</section>
          <section><small>Adapter 2 throughput</small><strong>{(500/report.runs[2].seconds).toFixed(1)} q/s</strong>Across the full suite</section>
        </div>
        <section className="chart">
          <h2>Accuracy by model</h2>
          {report.runs.map((r,i) => <div className="score" key={r.model}>
            <span>{labels[i]}</span><meter min="0" max={rows.length} value={counts[i]} aria-label={labels[i]}/>
            <strong>{percent(counts[i]/rows.length)}</strong><small>{r.seconds.toFixed(1)} s</small></div>)}
          <p>Times cover all 500 questions after loading. Each score uses the highest-ranked answer letter. Chance accuracy is 25%.</p>
        </section>
        {report.generated && <>
          <h2>Open-ended tests · 18 separate tasks</h2>
          <section className="table"><table>
            <thead><tr><th>Model</th><th>Python functions</th><th>Bug fixes</th><th>Exact math</th><th>Math format errors</th></tr></thead>
            <tbody>{report.generated.map((r,i)=><tr key={i}>
              <td>{labels[i]}</td><td>{r.code}/5</td><td>{r.repair}/3</td><td>{r.math}/10</td><td>{r.formatErrors}</td>
            </tr>)}</tbody>
          </table><p>Docker checks the generated code. Math format errors count as missed answers.</p></section>
        </>}
        <div className="intro"><h2>Question review ({visible.length})</h2>
          <select aria-label="Filter answers" value={filter} onChange={e=>{setFilter(e.target.value);setPage(0);}}>
            {['All answers','Gained','Lost','Adapter 2 errors'].map(f=><option key={f}>{f}</option>)}</select></div>
        <section className="table"><table><thead><tr><th>Problem</th><th>Key</th>{labels.map(l=><th key={l}>{l}</th>)}</tr></thead>
          <tbody>{visible.slice(page*10,page*10+10).map(c=><tr key={c.id}>
            <td><details><summary>#{c.id} · {c.category}</summary>{c.question}</details></td><td>{c.answer}</td>
            {c.answers.map((a,i)=><td key={i} className={c.correct[i]?'hit':'failed'}>{a} {c.correct[i]?'✓':'×'}</td>)}
          </tr>)}</tbody></table>
          {!visible.length && <p>No questions match this filter.</p>}
          <div className="bar"><button disabled={!page} onClick={()=>setPage(page-1)}>Previous</button>
            Page {page+1} of {Math.max(1,Math.ceil(visible.length/10))}
            <button disabled={(page+1)*10>=visible.length} onClick={()=>setPage(page+1)}>Next</button></div>
        </section>
        <p>Suite {report.suite.slice(0,12)} · Synthetic questions measure answer selection. Use the model test to check generated code in Docker.</p>
      </>}
    </main>
  </>;
}
