const dashboards = [
  ['Core chat', 'http://127.0.0.1:3213/#chat'],
  ['NA decisions', 'http://127.0.0.1:3213/#na'],
  ['Latest results', 'http://127.0.0.1:3213/#models'],
  ['Vision training', 'http://127.0.0.1:3211/'],
  ['Benchmarks', 'http://127.0.0.1:3210/?benchmarks'],
  ['Model test', 'http://127.0.0.1:3210/'],
] as const;

export function DashboardLinks({ current }: { current: 'Benchmarks' | 'Model test' }) {
  return <nav aria-label="Dashboards" className="dashboard-links">
    {dashboards.filter(([label]) => label !== current).map(([label, href]) =>
      <a key={href} href={href}>{label}</a>
    )}
  </nav>;
}
