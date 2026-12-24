import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it } from 'vitest';
import { DashboardLinks } from './DashboardLinks';

it.each(['Benchmarks', 'Model test'] as const)('links from %s to the other five local surfaces', current => {
  const html = renderToStaticMarkup(<DashboardLinks current={current} />);
  const urls = Array.from(html.matchAll(/href="([^"]+)"/g), match => match[1]);
  expect(urls).toEqual([
    'http://127.0.0.1:3213/#chat',
    'http://127.0.0.1:3213/#na',
    'http://127.0.0.1:3213/#models',
    'http://127.0.0.1:3211/',
    current === 'Benchmarks' ? 'http://127.0.0.1:3210/' : 'http://127.0.0.1:3210/?benchmarks',
  ]);
});
