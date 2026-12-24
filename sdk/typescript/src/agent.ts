/** Authenticated agent client. Use the backend URL, not the decision service. */
import type { AgentRun, ModelOption, RunInput } from './agent.generated.js';
export type { AgentRun, ModelOption, RunInput, RunState } from './agent.generated.js';

export class CodingAgent {
  constructor(private readonly backend: string, private readonly token: string,
    private readonly repo: string, private readonly send: typeof fetch = fetch) {}

  private async request<T>(suffix: string, body?: object): Promise<T> {
    const url = new URL('/api/agent/' + (suffix === 'models' ? 'models' : 'runs' + suffix), this.backend);
    if (!body) url.searchParams.set('repo', this.repo);
    const response = await this.send(url, {
      method: body ? 'POST' : 'GET',
      redirect: 'error',
      headers: { authorization: 'Bearer ' + this.token, 'content-type': 'application/json' },
      body: body && JSON.stringify({ ...body, repo: this.repo }),
    });
    if (!response.ok) throw new Error('Agent HTTP ' + response.status);
    return response.json() as Promise<T>;
  }

  private path(id: string) {
    if (!/^[a-zA-Z0-9_-]{1,80}$/.test(id)) throw new Error('Invalid run ID');
    return '/' + id;
  }

  plan(input: RunInput) {
    this.path(input.id);
    return this.request<AgentRun>('', input);
  }

  models() { return this.request<ModelOption[]>('models'); }
  list() { return this.request<AgentRun[]>(''); }
  get(id: string) { return this.request<AgentRun>(this.path(id)); }
  cancel(id: string) { return this.request<AgentRun>(this.path(id) + '/cancel', {}); }
  verify(id: string) { return this.request<AgentRun>(this.path(id) + '/verify', {}); }
  repair(id: string, instruction: string, model?: string) {
    return this.request<AgentRun>(this.path(id) + '/repair', { instruction, model });
  }
  approve(id: string, base: string, digest: string) {
    return this.request<AgentRun>(this.path(id) + '/approve', { base, digest });
  }
}
