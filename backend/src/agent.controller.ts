import { Body, Controller, Get, HttpException, NotFoundException, Param, Post, Query, ServiceUnavailableException } from '@nestjs/common';
import { execFile } from 'node:child_process';
import { resolve } from 'node:path';
import { AuthUser, CurrentUser } from './auth/auth.guard';

const allowed = ['verify', 'cancel', 'approve', 'export', 'repair'];

@Controller('agent')
export class AgentController {
  private active = 0;
  private loading = false;

  private run(user: AuthUser, repo: string, action: string, body: Record<string, unknown> = {}) {
    if (!process.env.DRAGONFLY_AGENT_CONFIG) throw new NotFoundException();
    if (this.active >= 4 || JSON.stringify(body).length > 8000) throw new HttpException('Busy or oversized request', 429);
    this.active++;
    return new Promise((ok, fail) => {
      const child = execFile(process.env.DRAGONFLY_AGENT_PYTHON || 'python',
        [resolve(__dirname, '../../agent/worker.py')], {
          windowsHide: true, timeout: action === 'load' ? 220000 : 110000, maxBuffer: 5000000,
          env: { ...process.env, DRAGONFLY_AGENT_CONFIG: process.env.DRAGONFLY_AGENT_CONFIG },
        },
        (err, stdout) => {
          this.active--;
          try {
            if (err) throw err;
            const value = JSON.parse(stdout);
            if (value.error) return fail(new HttpException(value.error, value.error === 'forbidden' ? 403 : 409));
            ok(value);
          } catch {
            fail(new ServiceUnavailableException('Agent worker unavailable'));
          }
        });
      child.stdin?.on('error', () => undefined);
      child.stdin?.end(JSON.stringify({ owner: user.id, repo, action, body }));
    });
  }

  @Get('models')
  models(@CurrentUser() user: AuthUser, @Query('repo') repo: string) {
    return this.run(user, repo, 'models');
  }

  @Post('models/load')
  async load(@CurrentUser() user: AuthUser, @Body() body: Record<string, unknown>) {
    if (this.loading) throw new HttpException('model_loading', 409);
    this.loading = true;
    try {
      return await this.run(user, String(body.repo), 'load', { model: body.model });
    } finally {
      this.loading = false;
    }
  }

  @Post('inspect')
  inspect(@CurrentUser() user: AuthUser, @Body() body: Record<string, unknown>) {
    return this.run(user, String(body.repo), 'inspect', { kind: body.kind });
  }

  @Post('runs')
  create(@CurrentUser() user: AuthUser, @Body() body: Record<string, unknown>) {
    return this.run(user, String(body.repo), 'plan', body);
  }

  @Get('runs')
  list(@CurrentUser() user: AuthUser, @Query('repo') repo: string) {
    return this.run(user, repo, 'list');
  }

  @Get('runs/:id')
  read(@CurrentUser() user: AuthUser, @Query('repo') repo: string, @Param('id') id: string) {
    return this.run(user, repo, 'get', { id });
  }

  @Post('runs/:id/:action')
  change(@CurrentUser() user: AuthUser, @Param('id') id: string, @Param('action') action: string, @Body() body: Record<string, unknown>) {
    if (!allowed.includes(action)) throw new NotFoundException();
    return this.run(user, String(body.repo), action, { ...body, id });
  }

  @Post('memory/:action')
  memory(@CurrentUser() user: AuthUser, @Param('action') action: string, @Body() body: Record<string, unknown>) {
    if (!['memory', 'preview', 'remember', 'forget'].includes(action)) throw new NotFoundException();
    return this.run(user, String(body.repo), action, body);
  }
}
