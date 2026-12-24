let renderCount = 0;

/** Mermaid source -> SVG markup. Mermaid is large, so it loads on first use; the theme follows the system's. */
export async function renderMermaid(source: string): Promise<string> {
  const { default: mermaid } = await import('mermaid');
  const dark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  mermaid.initialize({ startOnLoad: false, theme: dark ? 'dark' : 'default', securityLevel: 'strict' });
  const { svg } = await mermaid.render(`mermaid-${++renderCount}`, source);
  return svg;
}
