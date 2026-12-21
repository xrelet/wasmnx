import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function tryGit(args) {
  try {
    return execFileSync('git', args, {
      cwd: __dirname,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
  } catch {
    return '';
  }
}

function readPackageVersion() {
  try {
    const raw = fs.readFileSync(path.join(__dirname, 'package.json'), 'utf8');
    const pkg = JSON.parse(raw);
    return typeof pkg.version === 'string' ? pkg.version.trim() : '';
  } catch {
    return '';
  }
}

export function resolveBuildInfo(isServe, env = {}) {
  if (isServe) {
    return {
      label: 'dev',
      title: 'Local development build',
    };
  }

  const rawVer = (env.WASMNX_VERSION || readPackageVersion() || '').trim();
  const ver = rawVer
    ? /^[0-9]/.test(rawVer)
      ? `v${rawVer}`
      : rawVer
    : '';
  const sha = (env.WASMNX_COMMIT_SHA || env.CF_PAGES_COMMIT_SHA || tryGit(['rev-parse', '--short', 'HEAD']))
    .trim()
    .slice(0, 7);
  const date = (
    env.WASMNX_COMMIT_DATE ||
    tryGit(['show', '-s', '--format=%cs', 'HEAD']) ||
    new Date().toISOString().slice(0, 10)
  ).trim();

  const versionToken = ver || (sha ? sha : 'release');
  const label = date ? `${versionToken} · ${date}` : versionToken;
  const titleParts = [];
  if (ver) titleParts.push(ver);
  if (sha) titleParts.push(`commit ${sha}`);
  if (date) titleParts.push(date);
  return {
    label,
    title: titleParts.join(' · ') || label,
  };
}
