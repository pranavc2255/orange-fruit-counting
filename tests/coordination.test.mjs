import test from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import { configChecked, taskChecked, quote, remoteUrl, sshArgs, gitSsh } from '../tools/ubuntu.mjs';

test('home-relative Git endpoint and explicit verified SSH settings', () => {
  const c = configChecked({ host: 'researcher@gpu-host.example' });
  assert.equal(remoteUrl(c), 'researcher@gpu-host.example:projects/fruit-counting/repo.git');
  assert.ok(sshArgs(c).includes('BatchMode=yes'));
  assert.ok(sshArgs(c).includes('StrictHostKeyChecking=yes'));
  assert.ok(!sshArgs(c).some(x => /accept-new|=no$/.test(x)));
});
test('reject shell syntax, absolute roots, traversal, invalid ports and task IDs', () => {
  for (const host of ['-oProxyCommand=x', 'u@host;echo x', 'a b', 'u@$(id)']) {
    assert.throws(() => configChecked({ host }));
  }
  for (const root of ['/tmp/x', '../x', 'projects/../x', 'x;id', 'x y']) {
    assert.throws(() => configChecked({ host: 'ubuntu', root }));
  }
  for (const port of [0, 65536, '22']) assert.throws(() => configChecked({ host: 'ubuntu', port }));
  for (const task of ['../x', '-x', 'a b', 'x;id', 'x'.repeat(65), undefined]) assert.throws(() => taskChecked(task));
  assert.equal(taskChecked('audit-001'), 'audit-001');
});
test('quote apostrophes and preserve literal shell substitutions', () => {
  assert.equal(quote("a'b$(id)"), "'a'\"'\"'b$(id)'");
});
test('private key paths with spaces are quoted for Git shell and argv-safe for SSH', () => {
  const identityFile = resolve('Test User', '.ssh', 'fruit_key');
  const c = configChecked({ host: 'ubuntu', identityFile, port: 2222 });
  assert.ok(sshArgs(c).includes(identityFile));
  assert.ok(gitSsh(c).includes("-i " + quote(identityFile.replaceAll('\\', '/'))));
  assert.ok(gitSsh(c).includes('-p 2222'));
});
