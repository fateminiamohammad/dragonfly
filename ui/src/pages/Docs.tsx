import { useEffect, useMemo, useRef, useState } from 'react';
import { DOCS, HOME, REPO, docGroups, docHref, parseDocsHash, renderDoc } from '../docs';
import { renderMermaid } from '../mermaid';

function scrollToAnchor(anchor: string) {
  if (anchor) document.getElementById(anchor)?.scrollIntoView();
  else window.scrollTo(0, 0);
}

/** The project's docs/ folder, bundled into the UI: sidebar of pages, the page itself, Mermaid diagrams drawn. */
export function Docs() {
  const [route, setRoute] = useState(() => parseDocsHash(window.location.hash));
  const article = useRef<HTMLElement>(null);
  const anchor = useRef(route.anchor);
  anchor.current = route.anchor;

  useEffect(() => {
    const onHash = () => setRoute(parseDocsHash(window.location.hash));
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const doc = DOCS[route.doc];
  const rendered = useMemo(() => (doc ? renderDoc(doc.name, doc.source) : null), [doc]);

  // a new page: put its HTML in, then draw its diagrams one by one (they change the layout, so scroll again after)
  useEffect(() => {
    const el = article.current;
    if (!el || !rendered) return;
    el.innerHTML = rendered.html;
    scrollToAnchor(anchor.current);
    let cancelled = false;
    (async () => {
      for (const pre of Array.from(el.querySelectorAll<HTMLPreElement>('pre.mermaid'))) {
        try {
          const svg = await renderMermaid(pre.textContent ?? '');
          if (cancelled) return;
          const diagram = document.createElement('div');
          diagram.className = 'diagram';
          diagram.innerHTML = svg;
          pre.replaceWith(diagram);
        } catch (e) {
          if (cancelled) return;
          pre.classList.add('failed');
          const error = document.createElement('p');
          error.className = 'error small';
          error.textContent = `This diagram could not be drawn: ${String((e as Error)?.message ?? e)}`;
          pre.after(error);
        }
      }
      if (!cancelled && anchor.current) scrollToAnchor(anchor.current);
    })();
    return () => {
      cancelled = true;
    };
  }, [rendered]);

  // same page, another section
  useEffect(() => {
    if (rendered) scrollToAnchor(route.anchor);
  }, [route.anchor]);

  return (
    <div className="docs">
      <aside className="docs-nav">
        {docGroups().map((group) => (
          <div key={group.title}>
            <h3>{group.title}</h3>
            {group.docs.map((d) => (
              <div key={d.name}>
                <a href={docHref(d.name)} className={d.name === route.doc ? 'active' : ''}>
                  {d.title}
                </a>
                {d.name === route.doc && rendered && (
                  <ul className="toc">
                    {rendered.headings
                      .filter((h) => h.depth === 2)
                      .map((h) => (
                        <li key={h.id}>
                          <a href={docHref(d.name, h.id)} className={h.id === route.anchor ? 'active' : ''}>
                            {h.text}
                          </a>
                        </li>
                      ))}
                  </ul>
                )}
              </div>
            ))}
          </div>
        ))}
        <a className="small" href={doc ? `${REPO}/blob/main/docs/${doc.name}.md` : `${REPO}/tree/main/docs`} target="_blank" rel="noreferrer">
          {doc ? 'This page' : 'docs/'} on GitHub ↗
        </a>
      </aside>
      {doc ? (
        <article ref={article} className="card doc" />
      ) : (
        <div className="card">
          <p>
            There is no page named <code>{route.doc}</code>. <a href={docHref(HOME)}>Go to the overview</a>.
          </p>
        </div>
      )}
    </div>
  );
}
