import { Suspense, lazy, useEffect, useState } from 'react';
import { api, getToken, setToken } from './api';
import { Batch } from './pages/Batch';
import { Flows } from './pages/Flows';
import { Agent } from './pages/Agent';
import { Keys } from './pages/Keys';
import { Login } from './pages/Login';
import { Media } from './pages/Media';
import { Model } from './pages/Model';
import { Playground } from './pages/Playground';
import { Review } from './pages/Review';
import { Specialists } from './pages/Specialists';
import { Usage } from './pages/Usage';

// the docs (every page of docs/ and a Markdown renderer) load only when someone opens them
const Docs = lazy(() => import('./pages/Docs').then((m) => ({ default: m.Docs })));

const PAGES = {
  playground: 'Playground',
  media: 'Media',
  specialists: 'Specialists',
  flows: 'Flows',
  agent: 'Coding agent',
  batch: 'Batch',
  review: 'Review',
  keys: 'API keys',
  usage: 'Usage',
  model: 'Model & plugins',
  docs: 'Docs',
} as const;
type Page = keyof typeof PAGES;

/** `#keys` -> keys; a page may keep its own state after a slash (`#docs/SWARM/agent-flows`). */
function pageFromHash(): Page {
  const h = window.location.hash.slice(1).split('/')[0];
  return h in PAGES ? (h as Page) : 'playground';
}

export function App() {
  const [email, setEmail] = useState<string | null>(null);
  const [checked, setChecked] = useState(false);
  const [page, setPage] = useState<Page>(pageFromHash);

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    const onLogout = () => setEmail(null);
    window.addEventListener('hashchange', onHash);
    window.addEventListener('dragonfly:logout', onLogout);
    if (getToken()) {
      api<{ email: string }>('/me')
        .then((u) => setEmail(u.email))
        .catch(() => setEmail(null))
        .finally(() => setChecked(true));
    } else setChecked(true);
    return () => {
      window.removeEventListener('hashchange', onHash);
      window.removeEventListener('dragonfly:logout', onLogout);
    };
  }, []);

  if (!checked) return null;
  if (!email) return <Login onLogin={setEmail} />;

  return (
    <div className="shell">
      <header>
        <span className="brand">
          <span className="logo">◇</span> Dragonfly
        </span>
        <nav>
          {(Object.keys(PAGES) as Page[]).filter(p => p !== 'agent' || import.meta.env.VITE_AGENT === 'true').map((p) => (
            <a key={p} href={`#${p}`} className={p === page ? 'active' : ''}>
              {PAGES[p]}
            </a>
          ))}
        </nav>
        <span className="grow" />
        <span className="muted small">{email}</span>
        <button
          onClick={() => {
            setToken(null);
            setEmail(null);
          }}
        >
          Sign out
        </button>
      </header>
      <main>
        {page === 'playground' && <Playground />}
        {page === 'media' && <Media />}
        {page === 'specialists' && <Specialists />}
        {page === 'flows' && <Flows />}
        {page === 'agent' && <Agent />}
        {page === 'batch' && <Batch />}
        {page === 'review' && <Review />}
        {page === 'keys' && <Keys />}
        {page === 'usage' && <Usage />}
        {page === 'model' && <Model />}
        {page === 'docs' && (
          <Suspense fallback={<p className="muted">Loading the docs…</p>}>
            <Docs />
          </Suspense>
        )}
      </main>
    </div>
  );
}
