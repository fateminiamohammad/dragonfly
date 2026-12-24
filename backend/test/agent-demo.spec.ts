import { readFileSync } from 'node:fs';
import { demoFixture, startDemo } from '../src/agent-demo';

const image = 'sha256:' + 'a'.repeat(64);

it('uses a temporary Git fixture with writes, escalation and training off', () => {
  const fixture = demoFixture(image);
  try {
    const cfg = JSON.parse(readFileSync(fixture.path, 'utf8'));
    expect(cfg.allowTeacher).toBe(false);
    expect(Object.keys(cfg.projects)).toEqual(['demo']);
    expect(cfg.projects.demo).toMatchObject({ image, apply: false, trainingAllowed: false });
    expect(cfg.projects.demo.localModels.small.model).not.toEqual(cfg.local.model);
    expect(readFileSync(cfg.projects.demo.root + '/solution.py', 'utf8')).toContain('a - b');
  } finally {
    fixture.cleanup();
  }
  expect(() => demoFixture('not-pinned')).toThrow();
});

it('scopes local sessions to the demo origin, JWT and allowed endpoints', async () => {
  const previous = { ...process.env };
  const { app, cleanup } = await startDemo(0, image);
  try {
    const origin = await app.getUrl();
    const issue = (site: string) => fetch(origin + '/api/demo/session', { method: 'POST', headers: { origin: site } });
    expect((await issue('https://example.org')).status).toBe(403);
    expect((await fetch(origin + '/api/agent/runs?repo=demo')).status).toBe(401);
    const { token } = await (await issue(origin)).json();
    const headers = { origin, authorization: 'Bearer ' + token };
    const load = origin + '/api/agent/models/load';
    expect((await fetch(load, { method: 'POST', headers: { origin } })).status).toBe(401);
    const unknown = await fetch(load, { method: 'POST', headers: { ...headers, 'content-type': 'application/json' },
      body: JSON.stringify({ repo: 'demo', model: 'unknown' }) });
    expect(unknown.status).toBe(409);
    expect((await unknown.json()).message).toBe('unknown_model');
    expect(await (await fetch(origin + '/api/agent/runs?repo=demo', { headers })).json()).toEqual([]);
    for (const action of ['approve', 'export', 'repair']) {
      expect((await fetch(origin + '/api/agent/runs/test/' + action, { headers, method: 'POST' })).status).toBe(403);
    }
  } finally {
    await app.close();
    cleanup();
    process.env = previous;
  }
}, 30000);
