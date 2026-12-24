import { describe, expect, it } from 'vitest';
import { DOCS, HOME, REPO, docGroups, parseDocsHash, renderDoc, resolveImage, resolveLink, slugify } from './docs';

describe('docs', () => {
  it('bundles every page of docs/, with titles', () => {
    expect(Object.keys(DOCS)).toEqual(expect.arrayContaining([HOME, 'ALGORITHM', 'API', 'SWARM']));
    expect(DOCS.ALGORITHM.title).toBe('How Dragonfly works');
    const grouped = docGroups().flatMap((g) => g.docs.map((d) => d.name));
    expect(grouped.sort()).toEqual(Object.keys(DOCS).sort());
  });

  it('makes GitHub heading anchors', () => {
    expect(slugify('2. What happens to one request')).toBe('2-what-happens-to-one-request');
    expect(slugify('Train your own (UI → specialist in minutes)')).toBe('train-your-own-ui--specialist-in-minutes');
    expect(slugify('The `/v1` API')).toBe('the-v1-api');
  });

  it('parses the docs route', () => {
    expect(parseDocsHash('#docs')).toEqual({ doc: HOME, anchor: '' });
    expect(parseDocsHash('#docs/SWARM/agent-flows')).toEqual({ doc: 'SWARM', anchor: 'agent-flows' });
  });

  it('rewrites links for the UI', () => {
    const docs = ['SWARM', 'API'];
    expect(resolveLink('SWARM.md#train', 'API', docs)).toBe('#docs/SWARM/train');
    expect(resolveLink('./SWARM.md', 'API', docs)).toBe('#docs/SWARM');
    expect(resolveLink('#errors', 'API', docs)).toBe('#docs/API/errors');
    expect(resolveLink('../proto/plugin.proto', 'API', docs)).toBe(`${REPO}/blob/main/proto/plugin.proto`);
    expect(resolveLink('https://example.com/a#b', 'API', docs)).toBe('https://example.com/a#b');
    expect(resolveImage('images/tier-m-mask.svg')).not.toContain('github.com');
  });

  it('renders anchors, diagrams and web links', () => {
    const { html, headings } = renderDoc('API', '# API\n\n## Errors\n\n## Errors\n\n```mermaid\nflowchart LR\n  A --> B\n```\n\n[web](https://example.com) [here](#errors)', ['API']);
    expect(headings.map((h) => h.id)).toEqual(['api', 'errors', 'errors-1']);
    expect(html).toContain('<pre class="mermaid">flowchart LR\n  A --&gt; B</pre>');
    expect(html).toContain('<a href="https://example.com" target="_blank" rel="noreferrer">web</a>');
    expect(html).toContain('<a href="#docs/API/errors">here</a>');
  });

  it('has no broken links between pages', () => {
    const anchors = Object.fromEntries(Object.values(DOCS).map((d) => [d.name, new Set(renderDoc(d.name, d.source).headings.map((h) => h.id))]));
    const broken: string[] = [];
    for (const d of Object.values(DOCS)) {
      for (const [, doc, anchor] of renderDoc(d.name, d.source).html.matchAll(/href="#docs\/([^"/]+)(?:\/([^"]*))?"/g)) {
        const id = decodeURIComponent(anchor ?? '');
        if (!(doc in anchors) || (id && !anchors[doc].has(id))) broken.push(`${d.name} -> ${doc}${id ? `#${id}` : ''}`);
      }
    }
    expect(broken).toEqual([]);
  });
});
