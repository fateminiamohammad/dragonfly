const assert = require('node:assert/strict');
const vscode = require('vscode');

exports.run = async () => {
  const extension = vscode.extensions.getExtension('dragonfly-local.dragonfly-agent');
  assert.ok(extension);
  await extension.activate();
  const registered = await vscode.commands.getCommands(true);
  for (const { command } of extension.packageJSON.contributes.commands) {
    assert.ok(registered.includes(command), command);
  }
  assert.equal(extension.packageJSON.capabilities.untrustedWorkspaces.supported, false);
  await assert.rejects(vscode.commands.executeCommand('dragonfly.review'), /connect/);
  const { readRun, show } = require('./extension.js');
  const id = 'cli-01';
  const fixture = {id, state:'verified', digest:'digest-123', checks:[true,true], diff:'+replacement'};
  const calls = [];
  const read = async (...args) => { calls.push(args); return {...fixture}; };
  for (const state of ['verified', 'cancelled']) {
    fixture.state = state;
    const run = await readRun(read, '/runs/' + id, 'local', id);
    await show(run);
    const text = vscode.window.activeTextEditor.document.getText();
    for (const part of [state, id, fixture.digest, '[true,true]']) assert.ok(text.includes(part));
  }
  assert.deepEqual(calls, [['/runs/cli-01?repo=local'], ['/runs/cli-01?repo=local']]);
  console.log('Dragonfly run evidence and read-only reconnect passed.');
  console.log('Dragonfly extension activation, command registration and missing-credential checks passed.');
};
