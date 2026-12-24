import { execFile, execFileSync } from 'node:child_process';
import { promisify } from 'node:util';
import { INestApplication } from '@nestjs/common';
import { APP_GUARD } from '@nestjs/core';
import { JwtModule, JwtService } from '@nestjs/jwt';
import { Test } from '@nestjs/testing';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { AgentController } from '../src/agent.controller';
import { JwtAuthGuard } from '../src/auth/auth.guard';

describe('agent HTTP access', () => {
  let app: INestApplication;
  let address: string;
  const original = process.env.DRAGONFLY_AGENT_CONFIG;
  const root = mkdtempSync(join(tmpdir(), 'dragonfly-api-'));
  beforeAll(async () => {
    const mod = await Test.createTestingModule({
      imports: [JwtModule.register({ secret: 'temporary-test-key' })],
      controllers: [AgentController],
      providers: [{ provide: APP_GUARD, useClass: JwtAuthGuard }],
    }).compile();
    app = mod.createNestApplication();
    app.setGlobalPrefix('api');
    await app.listen(0, '127.0.0.1');
    address = (await app.getUrl()) + '/api/agent/runs?repo=sample';
  });
  afterAll(async () => {
    await app.close();
    if (original) process.env.DRAGONFLY_AGENT_CONFIG = original;
    else delete process.env.DRAGONFLY_AGENT_CONFIG;
    rmSync(root, { recursive: true, force: true });
  });
  it('requires authentication, opt-in and a matching owner', async () => {
    delete process.env.DRAGONFLY_AGENT_CONFIG;
    expect((await fetch(address)).status).toBe(401);
    const read = (sub: string) => fetch(address, { headers: { authorization: 'Bearer ' + app.get(JwtService).sign({ sub }) } });
    expect((await read('owner')).status).toBe(404);
    const config = join(root, 'config.json');
    writeFileSync(config, JSON.stringify({ database: join(root, 'test.db'), projects: { sample: { owners: ['owner'], root, file: 'solution.py' } } }));
    process.env.DRAGONFLY_AGENT_CONFIG = config;
    expect((await read('other')).status).toBe(403);
    expect(await (await read('owner')).json()).toEqual([]);
  }, 15000);

  it('lists only authorized model metadata and rejects unregistered IDs', async () => {
    const config = join(root, 'models.json');
    const local = { port: 1234, model: 'fixture', key: 'private', enabled: false };
    writeFileSync(config, JSON.stringify({ database: join(root, 'models.db'), local,
      projects: { sample: { owners: ['owner'], root, file: 'solution.py', localModels: {
        small: { ...local, label: 'Small', model: 'compact' },
      } } } }));
    process.env.DRAGONFLY_AGENT_CONFIG = config;
    const url = address.replace('/runs?', '/models?');
    const headers = (sub: string) => ({ authorization: 'Bearer ' + app.get(JwtService).sign({ sub }),
      'content-type': 'application/json' });
    expect((await fetch(url)).status).toBe(401);
    expect((await fetch(url, { headers: headers('other') })).status).toBe(403);
    expect(await (await fetch(url, { headers: headers('owner') })).json()).toEqual([
      { id: 'default', label: 'fixture', model: 'fixture', available: false, reason: 'model_disabled' },
      { id: 'small', label: 'Small', model: 'compact', available: false, reason: 'model_disabled' },
    ]);
    const denied = await fetch(address, { method: 'POST', headers: headers('owner'),
      body: JSON.stringify({ id: 'test', repo: 'sample', instruction: 'Edit', model: 'unlisted' }) });
    expect(denied.status).toBe(409);
    expect((await denied.json()).message).toBe('unknown_model');
  }, 15000);

  it('restricts file and Git inspection to the owner and registered tree', async () => {
    const repo = mkdtempSync(join(root, 'inspect-'));
    writeFileSync(join(repo, 'solution.py'), 'print(42)\n');
    for (const args of [['init', '-q'], ['add', 'solution.py'], ['-c', 'user.name=test', '-c', 'user.email=test@example.org', 'commit', '-qm', 'inspection']]) {
      execFileSync('git', args, { cwd: repo });
    }
    const config = join(root, 'inspect.json');
    writeFileSync(config, JSON.stringify({ database: join(root, 'inspect.db'), projects: { sample: { owners: ['owner'], root: repo, file: 'solution.py' } } }));
    process.env.DRAGONFLY_AGENT_CONFIG = config;
    const inspect = (sub: string, kind: string) => fetch(address.split('/runs')[0] + '/inspect', {
      method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer ' + app.get(JwtService).sign({ sub }) },
      body: JSON.stringify({ repo: 'sample', kind, path: '../config.json' }),
    });
    expect((await inspect('other', 'files')).status).toBe(403);
    expect((await (await inspect('owner', 'files')).json()).files).toEqual({ 'solution.py': 'print(42)\n' });
    expect((await (await inspect('owner', 'git')).json()).history).toContain('inspection');
  }, 15000);

  const live = process.env.DF_MODEL && process.env.DF_IMAGE ? it : it.skip;
  live('reviews a local model edit over HTTP, verifies in Docker and reconnects after cancellation', async () => {
    const config = join(root, 'integration.json');
    const file = join(root, 'solution.py');
    writeFileSync(file, 'def add(a,b): return a-b\n');
    for (const args of [['init', '-q'], ['add', 'solution.py'], ['-c', 'user.name=test', '-c', 'user.email=test@example.org', 'commit', '-qm', 'test']]) {
      execFileSync('git', args, { cwd: root });
    }
    const project = {
      owners: ['owner'], root, file: 'solution.py', image: process.env.DF_IMAGE,
      localModels: { small: { port: 1234, model: process.env.DF_SMALL_MODEL || process.env.DF_MODEL } },
      tests: [{ function: 'add', args: [2, 3], expected: 5 }], trainingAllowed: true,
    };
    writeFileSync(config, JSON.stringify({ database: join(root, 'integration.db'),
      local: { model: process.env.DF_MODEL, port: 1234 }, projects: { sample: project } }));
    process.env.DRAGONFLY_AGENT_CONFIG = config;
    const token = app.get(JwtService).sign({ sub: 'owner' });
    const cli = async (...args: string[]) => {
      const result = await promisify(execFile)(process.env.DRAGONFLY_AGENT_PYTHON || 'python',
        [join(__dirname, '../../agent/cli.py'), 'sample', ...args, '--port', new URL(address).port],
        { env: { ...process.env, DF_TOKEN: token }, windowsHide: true });
      return result.stdout;
    };
    const options = JSON.parse(await cli('models'));
    expect(options.map((m: {id: string}) => m.id)).toEqual(['default','small']);
    const plan = JSON.parse(await cli('plan','Fix addition. Replace a-b with a+b','--consent','--model','small'));
    expect(plan.model).toBe('small');
    expect(plan.route.model).toBe(process.env.DF_SMALL_MODEL || process.env.DF_MODEL);
    expect(plan.state).toBe('proposed');
    expect(plan.trainingInstruction).toBeUndefined();
    const review = await cli('get',plan.id,'--review');
    expect(review).toContain('+++ b/solution.py');
    expect(review).toContain('verify ' + plan.id);
    const verified = JSON.parse(await cli('verify',plan.id));
    expect(verified.checks).toEqual([true,true]);
    expect(verified.digest).toBe(plan.digest);
    expect(JSON.parse(await cli('cancel',plan.id)).state).toBe('cancelled');
    expect(JSON.parse(await cli('get',plan.id)).state).toBe('cancelled');
  }, 180000);
});
