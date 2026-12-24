const vscode = require('vscode');
const { window, commands } = vscode;
exports.activate = context => {
  const state = context.workspaceState;
  for (const action of ['connect','plan','review','verify','approve','cancel']) {
    context.subscriptions.push(commands.registerCommand('dragonfly.' + action, async () => {
      if (!vscode.workspace.isTrusted) return;
      if (action === 'connect') {
        const repo = await window.showInputBox({ prompt: 'Registered repository ID' });
        const token = await window.showInputBox({ password: true, prompt: 'Dragonfly JWT' });
        if (!repo || !token) return;
        await context.secrets.store('token', token);
        await state.update('repo', repo);
        await state.update('id', undefined);
        return;
      }
      const repo = state.get('repo');
      const token = await context.secrets.get('token');
      if (!repo || !token) throw Error('Run Dragonfly: connect');
      const root = 'http://127.0.0.1:3000/api/agent/runs';
      async function call(url, data) {
        const res = await fetch(url, { method: data ? 'POST' : 'GET', redirect: 'error',
          headers: { authorization: 'Bearer ' + token, 'content-type': 'application/json' },
          body: data && JSON.stringify(data) });
        if (!res.ok) throw Error('Agent returned ' + res.status);
        return res.json();
      }
      let id = state.get('id');
      if (action === 'review') {
        id = await window.showInputBox({ prompt: 'Run ID to inspect', value: id || '' });
        if (!id) return;
        if (!/^[a-zA-Z0-9_-]{1,80}$/.test(id)) throw Error('Invalid run ID');
      }
      if (action === 'plan') {
        const models = await call('http://127.0.0.1:3000/api/agent/models?repo=' + encodeURIComponent(repo));
        const choice = await window.showQuickPick([
          { label: 'Project routing', description: 'Use configured policy' },
          ...models.filter(m => m.available).map(m => ({ label: m.label, description: m.model, model: m.id })),
        ], { placeHolder: 'Choose a coding model' });
        if (!choice) return;
        const instruction = await window.showInputBox({ prompt: 'Change for ' + repo });
        if (!instruction) return;
        id = require('node:crypto').randomUUID();
        await state.update('id', id);
        await call(root, { repo, id, instruction, model: choice.model });
      }
      if (!id) throw Error('Plan a change first');
      const url = root + '/' + id;
      let run = await readRun(call, url, repo, id);
      if (action === 'review') await state.update('id', id);
      if (action === 'approve') {
        if (run.state !== 'verified') throw Error('Verify first');
        await show(run);
        if (await window.showWarningMessage('Apply ' + run.digest + ' to ' + repo + '?', { modal: true }, 'Apply') !== 'Apply') return;
      }
      if (['verify','approve','cancel'].includes(action)) {
        run = await call(url + '/' + action, { repo, base: run.base, digest: run.digest });
      }
      await show(run);
    }));
  }
};
async function readRun(call, url, repo, id) {
  const run = await call(url + '?repo=' + encodeURIComponent(repo));
  if (run.id !== id) throw Error('Unexpected run ID');
  return run;
}
exports.readRun = readRun;
exports.show = show;
async function show(run) {
  const content = [run.id, run.state, run.route?.model, run.plan, run.base, run.digest, JSON.stringify(run.checks), run.diff].join('\n');
  await vscode.window.showTextDocument(await vscode.workspace.openTextDocument({ language: 'diff', content }));
}
