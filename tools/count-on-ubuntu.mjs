#!/usr/bin/env node
// Submit local image files to the deployed counter using the existing private SSH connection.
import { randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { basename, dirname, extname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { configChecked, quote, sshArgs } from './ubuntu.mjs';

const here = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const formats = new Set(['.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff']);
function run(command, args) {
  const r = spawnSync(command, args, { encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error((r.stderr || r.stdout || command + ' failed').trim());
  return r.stdout;
}

async function main(args) {
  if (args.length !== 2) throw new Error('Usage: node tools/count-on-ubuntu.mjs <image-or-folder> <new-output-folder>');
  const input = resolve(args[0]), output = resolve(args[1]);
  if (existsSync(output)) throw new Error('Choose a new output folder.');
  const files = statSync(input).isDirectory()
    ? readdirSync(input, { withFileTypes: true }).filter(e => e.isFile()).map(e => resolve(input, e.name))
    : [input];
  const images = files.filter(f => formats.has(extname(f).toLowerCase())).sort();
  if (!images.length) throw new Error('No supported image files.');
  const c = configChecked(JSON.parse(readFileSync(resolve(here, 'coordination.local.json'), 'utf8')));
  const connection = sshArgs(c);
  // scp uses -P for port and shares the remaining OpenSSH options.
  const transfer = connection.slice(0, -1);
  transfer[transfer.indexOf('-p')] = '-P';
  const id = 'predict-' + randomUUID();
  const relative = c.root + '/artifacts/' + id;
  const prefix = 'set -eu; R=$(cd "$HOME"/' + quote(c.root) + ' && pwd -P); cd "$R/worktrees/pipeline"; ';
  const ssh = cmd => run('ssh', [...connection, prefix + cmd]);
  ssh('mkdir "$R/artifacts/' + id + '" && mkdir "$R/artifacts/' + id + '/input"');
  console.log('Ubuntu job ' + id + ' | ' + images.length + ' image(s)');
  for (let i = 0; i < images.length; i += 32) {
    run('scp', [...transfer, ...images.slice(i, i + 32), c.host + ':' + relative + '/input/']);
  }
  ssh('export YOLO_CONFIG_DIR="$R/artifacts/ultralytics-config" YOLO_AUTOINSTALL=false YOLO_OFFLINE=true; ' +
      'python3 tools/gpu_job.py start "$R" ' + id + ' -- "$R/envs/fruit-counting/bin/python" tools/count_fruit.py predict ' +
      '--policy configs/nano-shuffle1-policy.json --model "$R/artifacts/baseline-nano/weights/best.pt" ' +
      '--source "$R/artifacts/' + id + '/input" --output "$R/artifacts/' + id + '/output"');
  let state;
  do {
    await delay(2000);
    state = JSON.parse(ssh('python3 tools/gpu_job.py status "$R" ' + id)).state;
  } while (state === 'queued' || state === 'running');
  if (ssh('if test -s "$R/artifacts/' + id + '/output/counts.json"; then echo ready; fi').trim() === 'ready') {
    mkdirSync(dirname(output), { recursive: true });
    run('scp', [...transfer, '-r', c.host + ':' + relative + '/output', output]);
    const report = JSON.parse(readFileSync(resolve(output, 'counts.json'), 'utf8'));
    for (const row of report.images) console.log(basename(row.image) + ' | ' + (row.error || row.count));
    console.log(output);
  }
  if (state !== 'succeeded') {
    throw new Error('Ubuntu job ' + state + '\n' + ssh('tail -n 12 "$R/runs/gpu/' + id + '/job.log"'));
  }
}
main(process.argv.slice(2)).catch(e => { console.error(e.message); process.exitCode = 1; });
