import { expect, it } from 'vitest';
import { CodingAgent } from './index.js';

it('resumes by ID and sends only the reviewed base and digest', async () => {
  const calls: Request[] = [];
  const send: typeof fetch = async (input, init) => {
    calls.push(new Request(input, init));
    return Response.json({ id: 'run', state: 'verified' });
  };
  const client = new CodingAgent('http://localhost:3000', 'fixture', 'my demo', send);
  await client.get('run');
  await client.approve('run', 'base', 'patch');
  await client.cancel('run');
  expect(calls.map(c => c.method)).toEqual(['GET', 'POST', 'POST']);
  expect(new URL(calls[0].url).searchParams.get('repo')).toBe('my demo');
  expect(await calls[1].json()).toEqual({ repo: 'my demo', base: 'base', digest: 'patch' });
  expect(calls[2].url).toMatch(/runs\/run\/cancel$/);
  expect(() => client.get('../admin')).toThrow();
});

it('scopes model choices and passes the alias to plans and repairs', async () => {
  const calls: Request[] = [];
  const client = new CodingAgent('http://localhost:3000', 'fixture', 'demo', async (input, init) => {
    calls.push(new Request(input, init));
    return Response.json([]);
  });
  await client.models();
  await client.plan({ id: 'new', model: 'small', instruction: 'Fix' });
  await client.repair('new', 'Retry', 'default');
  expect(calls[0].url).toBe('http://localhost:3000/api/agent/models?repo=demo');
  expect((await calls[1].json()).model).toBe('small');
  expect((await calls[2].json()).model).toBe('default');
});
