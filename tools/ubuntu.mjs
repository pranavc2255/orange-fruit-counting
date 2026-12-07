#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, resolve, isAbsolute } from 'node:path';

const project = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export function quote(value) {
  return "'" + String(value).replaceAll("'", "'\"'\"'") + "'";
}
export function configChecked(config) {
  if (!/^(?:[a-zA-Z0-9_.-]+@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(config.host ?? '')) {
    throw new Error('host must be an SSH alias or user@hostname/IP');
  }
  const root = config.root ?? 'projects/fruit-counting';
  if (!/^[a-zA-Z0-9_-]+(?:\/[a-zA-Z0-9_-]+)*$/.test(root)) {
    throw new Error('root must be a relative path under the Ubuntu home, without .. or spaces');
  }
  const port = config.port ?? 22;
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid SSH port');
  if (config.identityFile && !isAbsolute(config.identityFile)) throw new Error('identityFile must be absolute');
  return { ...config, root, port };
}
export function taskChecked(task) {
  if (!/^[a-z0-9][a-z0-9-]{0,63}$/.test(task ?? '')) throw new Error('Use a unique lowercase task id (letters, numbers, hyphens; max 64)');
  return task;
}
export function sshArgs(c) {
  return ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=8',
    '-p', String(c.port), ...(c.identityFile ? ['-i', c.identityFile] : []), c.host];
}
export function gitSsh(c) {
  // Git interprets GIT_SSH_COMMAND with a POSIX shell, including on Windows.
  const identity = c.identityFile?.replaceAll('\\', '/');
  return ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=8',
    '-p', String(c.port), ...(identity ? ['-i', quote(identity)] : [])].join(' ');
}
export function remoteUrl(c) {
  return `${c.host}:${c.root}/repo.git`; // scp-style Git path is relative to remote $HOME.
}

function exec(command, args, options = {}) {
  const result = spawnSync(command, args, { cwd: project, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024, ...options });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${command} failed (${result.status})\n${result.stderr ?? ''}${result.stdout ?? ''}`);
  return result.stdout ?? '';
}
function remote(c, command, input) {
  return exec('ssh', [...sshArgs(c), command], { input });
}
function worker(c, action, task, extra = [], input) {
  const root = `"$HOME"/${quote(c.root)}`;
  return remote(c, `root=${root}; bash "$root/bin/host-agent.sh" ${quote(action)} "$root" ${quote(task)} ${extra.map(quote).join(' ')}`, input);
}

export function main(args = process.argv.slice(2)) {
  const [action, task, promptFile] = args;
  if (!action || action === 'help') {
    console.log('node tools/ubuntu.mjs probe|setup|run <task> <prompt-file>|status <task>|logs <task>|diff <task>|publish <task>|fetch <task>|cancel <task>');
    console.log('Uses coordination.local.json (copy coordination.example.json and set your Ubuntu username).');
    return;
  }
  const config = configChecked(JSON.parse(readFileSync(resolve(project, 'coordination.local.json'), 'utf8')));
  const gitEnv = { ...process.env, GIT_SSH_COMMAND: gitSsh(config) };
  let output;
  if (action === 'probe') {
    output = remote(config, 'bash -s', readFileSync(resolve(project, 'tools/probe-host.sh'), 'utf8'));
  } else if (action === 'setup') {
    const root = `"$HOME"/${quote(config.root)}`;
    output = remote(config, `root=${root}; mkdir -p "$root/bin" && cat > "$root/bin/host-agent.sh" && bash "$root/bin/host-agent.sh" setup "$root"`,
      readFileSync(resolve(project, 'tools/host-agent.sh'), 'utf8'));
  } else if (action === 'run') {
    taskChecked(task);
    if (!promptFile) throw new Error('Prompt file is required');
    const prompt = readFileSync(resolve(project, promptFile), 'utf8').replace(/^\uFEFF/, '');
    if (!prompt.trim()) throw new Error('Prompt file is empty');
    if (exec('git', ['status', '--porcelain']).trim()) throw new Error('Commit local source changes before dispatching a host task');
    const sha = exec('git', ['rev-parse', 'HEAD']).trim();
    exec('git', ['push', remoteUrl(config), `${sha}:refs/heads/codex/input/${task}`], { env: gitEnv });
    output = worker(config, 'submit', task, [sha], prompt);
  } else if (['status', 'logs', 'diff', 'publish', 'cancel'].includes(action)) {
    output = worker(config, action, taskChecked(task));
  } else if (action === 'fetch') {
    taskChecked(task);
    output = exec('git', ['fetch', remoteUrl(config), `refs/heads/codex/${task}:refs/remotes/ubuntu/codex/${task}`], { env: gitEnv });
    output += `Review: git diff HEAD...refs/remotes/ubuntu/codex/${task}\n`;
  } else {
    throw new Error(`Unknown command: ${action}`);
  }
  process.stdout.write(output);
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try { main(); } catch (error) { console.error(error.message); process.exitCode = 1; }
}
