import { Marked, type Token } from 'marked';

/** Every page of docs/, bundled at build time (the UI image gets docs/ as the named build context `docs`). */
const SOURCES = import.meta.glob('../../docs/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>;
const IMAGES = import.meta.glob('../../docs/images/*', { query: '?url', import: 'default', eager: true }) as Record<string, string>;

export const REPO = 'https://github.com/fateminiamohammad/dragonfly';
export const HOME = 'OVERVIEW';

/** Sidebar order. A page that isn't listed still shows, under "More". */
const GROUPS: [string, string[]][] = [
  ['Start here', ['OVERVIEW', 'ALGORITHM', 'ARCHITECTURE']],
  ['Use it', ['API', 'PERCEPTION', 'SWARM', 'PLUGINS']],
  ['Models', ['MODEL', 'TRAINING']],
  ['Run it', ['LOCAL_DEVELOPMENT', 'DEPLOYMENT']],
];

export interface Doc {
  name: string;
  title: string;
  source: string;
}

export interface Heading {
  depth: number;
  text: string;
  id: string;
}

export const DOCS: Record<string, Doc> = Object.fromEntries(
  Object.entries(SOURCES).map(([path, source]) => {
    const name = path.split('/').pop()!.replace(/\.md$/, '');
    const title = /^# (.+)$/m.exec(source)?.[1].replace(/[`*_]/g, '') ?? name;
    return [name, { name, title, source }];
  }),
);

/** Images keyed by repo path (`docs/images/tier-m-mask.svg`), valued by their URL in the build. */
const IMAGE_URLS: Record<string, string> = Object.fromEntries(
  Object.entries(IMAGES).map(([path, url]) => [path.replace(/^(\.\.\/)+/, ''), url]),
);

export function docGroups(docs: Record<string, Doc> = DOCS): { title: string; docs: Doc[] }[] {
  const listed = new Set(GROUPS.flatMap(([, names]) => names));
  const groups = GROUPS.map(([title, names]) => ({ title, docs: names.filter((n) => n in docs).map((n) => docs[n]) }));
  groups.push({ title: 'More', docs: Object.values(docs).filter((d) => !listed.has(d.name)) });
  return groups.filter((g) => g.docs.length);
}

/** `#docs/SWARM/agent-flows` -> { doc: 'SWARM', anchor: 'agent-flows' }; plain `#docs` is the overview. */
export function parseDocsHash(hash: string): { doc: string; anchor: string } {
  const [, doc = '', ...rest] = hash.replace(/^#/, '').split('/');
  return { doc: doc || HOME, anchor: decodeURIComponent(rest.join('/')) };
}

export function docHref(doc: string, anchor = ''): string {
  return `#docs/${doc}${anchor ? `/${encodeURIComponent(anchor)}` : ''}`;
}

/** GitHub's heading anchors (lower case, punctuation dropped, spaces to hyphens), so links work here and on GitHub. */
export function slugify(text: string): string {
  return text.trim().toLowerCase().replace(/[^\p{L}\p{M}\p{N}\p{Pc} -]/gu, '').replace(/ /g, '-');
}

/** `a/b/../c` relative to `base`, as a repo path. */
function resolvePath(base: string, path: string): string {
  const parts = path.startsWith('/') ? [] : base.split('/');
  for (const p of path.split('/')) {
    if (p === '..') parts.pop();
    else if (p && p !== '.') parts.push(p);
  }
  return parts.join('/');
}

/** Where a link in docs/<from>.md goes in the UI: another page here, an anchor, the repo on GitHub, or the web. */
export function resolveLink(href: string, from: string, docs: Iterable<string> = Object.keys(DOCS)): string {
  if (/^[a-z][a-z\d+.-]*:/i.test(href)) return href;
  const hash = href.indexOf('#');
  const path = hash < 0 ? href : href.slice(0, hash);
  const anchor = hash < 0 ? '' : href.slice(hash + 1);
  if (!path) return docHref(from, anchor);
  const target = resolvePath('docs', path);
  const doc = /^docs\/([^/]+)\.md$/.exec(target)?.[1];
  if (doc && new Set(docs).has(doc)) return docHref(doc, anchor);
  return `${REPO}/blob/main/${target}${anchor ? `#${anchor}` : ''}`;
}

export function resolveImage(src: string): string {
  if (/^[a-z][a-z\d+.-]*:/i.test(src)) return src;
  const target = resolvePath('docs', src);
  return IMAGE_URLS[target] ?? `${REPO}/raw/main/${target}`;
}

const ESCAPES: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
export const escapeHtml = (s: string) => s.replace(/[&<>"']/g, (c) => ESCAPES[c]);

function plainText(tokens: Token[]): string {
  return tokens
    .map((t) => {
      if (t.type === 'html') return '';
      if ('tokens' in t && t.tokens) return plainText(t.tokens);
      return 'text' in t ? String(t.text) : '';
    })
    .join('');
}

/**
 * Markdown -> HTML for the Docs page. Headings get GitHub's anchors, links and images are rewritten for the UI
 * (resolveLink, resolveImage), web links open in a new tab, and Mermaid blocks become `<pre class="mermaid">`
 * for the page to draw.
 */
export function renderDoc(name: string, source: string, docs: Iterable<string> = Object.keys(DOCS)): { html: string; headings: Heading[] } {
  const known = [...docs];
  const headings: Heading[] = [];
  const seen = new Map<string, number>();
  const marked = new Marked({
    gfm: true,
    walkTokens(token) {
      if (token.type === 'link') token.href = resolveLink(token.href, name, known);
      if (token.type === 'image') token.href = resolveImage(token.href);
    },
    renderer: {
      heading({ tokens, depth }) {
        const text = plainText(tokens);
        const slug = slugify(text);
        const n = seen.get(slug) ?? 0;
        seen.set(slug, n + 1);
        const id = n ? `${slug}-${n}` : slug;
        headings.push({ depth, text, id });
        return `<h${depth} id="${escapeHtml(id)}">${this.parser.parseInline(tokens)}</h${depth}>\n`;
      },
      code({ text, lang }) {
        return lang === 'mermaid' ? `<pre class="mermaid">${escapeHtml(text)}</pre>\n` : false;
      },
      link({ href, title, tokens }) {
        const web = /^https?:/i.test(href) ? ' target="_blank" rel="noreferrer"' : '';
        const tip = title ? ` title="${escapeHtml(title)}"` : '';
        return `<a href="${escapeHtml(href)}"${tip}${web}>${this.parser.parseInline(tokens)}</a>`;
      },
    },
  });
  return { html: marked.parse(source, { async: false }), headings };
}
