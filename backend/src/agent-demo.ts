/** Isolated loopback demo. Never imported by the production application. */
import { Controller, Module, Post } from '@nestjs/common';
import { APP_GUARD, NestFactory } from '@nestjs/core';
import { JwtModule, JwtService } from '@nestjs/jwt';
import type { NestExpressApplication } from '@nestjs/platform-express';
import { randomBytes, randomUUID } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import type { Request, Response, NextFunction } from 'express';
import { AgentController } from './agent.controller';
import { JwtAuthGuard, Public } from './auth/auth.guard';

const owner = randomUUID();
const root = resolve(__dirname, '../..');

@Controller('demo')
class SessionController {
  constructor(private readonly jwt: JwtService) {}

  @Public()
  @Post('session')
  session() {
    return { token: this.jwt.sign({ sub: owner }, { expiresIn: '15m' }) };
  }
}

@Module({
  imports: [JwtModule.register({ secret: randomBytes(32) })],
  controllers: [SessionController, AgentController],
  providers: [{ provide: APP_GUARD, useClass: JwtAuthGuard }],
})
class DemoModule {}

export function demoAccess(req: Request, res: Response, next: NextFunction) {
  const host = '127.0.0.1:' + req.socket.localPort;
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'");
  res.setHeader('X-Content-Type-Options', 'nosniff');
  if (req.headers.host !== host || (req.method !== 'GET' && req.headers.origin !== 'http://' + host)) {
    return res.sendStatus(403);
  }
  if (req.path.startsWith('/api/')) {
    const allowed = req.method === 'GET'
      ? /^\/api\/agent\/(models|runs(\/[a-zA-Z0-9_-]+)?)$/
      : /^\/api\/(demo\/session|agent\/models\/load|agent\/runs(\/[a-zA-Z0-9_-]+\/(verify|cancel))?)$/;
    if (!allowed.test(req.path)) return res.sendStatus(403);
  }
  next();
}

export function demoFixture(image: string) {
  if (!/^sha256:[a-f0-9]{64}$/.test(image)) throw Error('Provide a local Python image ID');
  const config = JSON.parse(readFileSync(join(root, 'agent/example.json'), 'utf8'));
  const folder = mkdtempSync(join(tmpdir(), 'dragonfly-demo-'));
  const repo = join(folder, 'sample');
  const cleanup = () => rmSync(folder, { recursive: true, force: true, maxRetries: 3 });
  try {
    mkdirSync(repo);
    writeFileSync(join(repo, 'solution.py'), 'def add(a, b): return a - b\n');
    for (const args of [['init', '-q'], ['add', 'solution.py'],
      ['-c', 'user.name=Demo', '-c', 'user.email=demo@example.invalid', 'commit', '-qm', 'Sample']]) {
      execFileSync('git', args, { cwd: repo, windowsHide: true });
    }
    const path = join(folder, 'config.json');
    writeFileSync(path, JSON.stringify({
      database: join(folder, 'runs.sqlite'), local: config.local, allowTeacher: false,
      projects: { demo: { ...config.projects.demo, root: repo, image, owners: [owner], allowModelLoad: true, apply: false, trainingAllowed: false } },
    }), { mode: 0o600 });
    return { path, cleanup };
  } catch (error) {
    cleanup();
    throw error;
  }
}

export async function startDemo(port: number, image: string) {
  const fixture = demoFixture(image);
  const python = join(root, 'model-service/.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  process.env.DRAGONFLY_AGENT_CONFIG = fixture.path;
  if (!process.env.DRAGONFLY_AGENT_PYTHON && existsSync(python)) process.env.DRAGONFLY_AGENT_PYTHON = python;
  const app = await NestFactory.create<NestExpressApplication>(DemoModule, { logger: false, abortOnError: false });
  try {
    app.use(demoAccess);
    app.setGlobalPrefix('api');
    app.useStaticAssets(join(root, 'ui/build/agent-demo'), { index: 'demo.html' });
    await app.listen(port, '127.0.0.1');
    return { app, cleanup: fixture.cleanup };
  } catch (error) {
    await app.close();
    fixture.cleanup();
    throw error;
  }
}

async function main() {
  const image = process.env.DF_IMAGE || execFileSync('docker',
    ['image', 'inspect', 'python:3-alpine', '--format', '{{.Id}}'], { encoding: 'utf8', windowsHide: true }).trim();
  const { app, cleanup } = await startDemo(3210, image);
  console.log('Dragonfly local model demo at ' + await app.getUrl());
  const close = async () => {
    await app.close();
    cleanup();
  };
  const timer = setTimeout(close, 2 * 60 * 60 * 1000);
  for (const signal of ['SIGTERM', 'SIGINT'] as const) {
    process.once(signal, () => { clearTimeout(timer); void close(); });
  }
}

if (require.main === module) void main();
