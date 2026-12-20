// Zero-dependency X.509 v3 self-signed TLS certificate generator for Vite dev/preview HTTPS.
// Produces an ECDSA P-256 certificate with IP + DNS Subject Alternative Names so
// https://localhost:5173 and https://127.0.0.1:5173 run in a browser Secure Context.

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DEFAULT_DNS_NAMES = ['localhost'];
const DEFAULT_IP_ADDRS = ['127.0.0.1'];
const CERT_VALIDITY_DAYS = 365;
const RENEW_BEFORE_DAYS = 7;

function derLength(len) {
  if (len < 0x80) {
    return Buffer.from([len]);
  }
  const bytes = [];
  let n = len;
  while (n > 0) {
    bytes.unshift(n & 0xff);
    n >>= 8;
  }
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function derTag(tag, content) {
  const buf = Buffer.isBuffer(content) ? content : Buffer.concat(content);
  return Buffer.concat([Buffer.from([tag]), derLength(buf.length), buf]);
}

function derSeq(items) {
  return derTag(0x30, items);
}

function derSet(items) {
  return derTag(0x31, items);
}

function derInt(bytes) {
  let buf = Buffer.from(bytes);
  while (buf.length > 1 && buf[0] === 0 && (buf[1] & 0x80) === 0) {
    buf = buf.subarray(1);
  }
  if (buf[0] & 0x80) {
    buf = Buffer.concat([Buffer.from([0x00]), buf]);
  }
  return derTag(0x02, buf);
}

function derBitString(bytes, unusedBits = 0) {
  return derTag(0x03, Buffer.concat([Buffer.from([unusedBits]), bytes]));
}

function derOctetString(bytes) {
  return derTag(0x04, bytes);
}

function derOid(oidStr) {
  const parts = oidStr.split('.').map((p) => Number(p));
  const out = [parts[0] * 40 + parts[1]];
  for (let i = 2; i < parts.length; i += 1) {
    let val = parts[i];
    if (val === 0) {
      out.push(0);
      continue;
    }
    const enc = [];
    while (val > 0) {
      enc.unshift(val & 0x7f);
      val >>>= 7;
    }
    for (let j = 0; j < enc.length - 1; j += 1) {
      enc[j] |= 0x80;
    }
    out.push(...enc);
  }
  return derTag(0x06, Buffer.from(out));
}

function derUtf8String(str) {
  return derTag(0x0c, Buffer.from(str, 'utf8'));
}

function derUtcTime(date) {
  const pad = (n) => String(n).padStart(2, '0');
  const yy = pad(date.getUTCFullYear() % 100);
  const mm = pad(date.getUTCMonth() + 1);
  const dd = pad(date.getUTCDate());
  const hh = pad(date.getUTCHours());
  const mi = pad(date.getUTCMinutes());
  const ss = pad(date.getUTCSeconds());
  return derTag(0x17, Buffer.from(`${yy}${mm}${dd}${hh}${mi}${ss}Z`, 'ascii'));
}

function derExplicit(tagNum, inner) {
  return derTag(0xa0 | tagNum, inner);
}

function derExtension(oid, valueDer, critical = false) {
  const items = [derOid(oid)];
  if (critical) {
    items.push(derTag(0x01, Buffer.from([0xff])));
  }
  items.push(derOctetString(valueDer));
  return derSeq(items);
}

function ipv4ToBuffer(ip) {
  const octets = ip.split('.').map((o) => Number(o));
  if (octets.length !== 4 || octets.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) {
    return null;
  }
  return Buffer.from(octets);
}

function toPem(label, derBuf) {
  const b64 = derBuf.toString('base64');
  const lines = b64.match(/.{1,64}/g) ?? [];
  return `-----BEGIN ${label}-----\n${lines.join('\n')}\n-----END ${label}-----\n`;
}

function generateSelfSignedCert(dnsNames, ipAddrs) {
  const { privateKey, publicKey } = crypto.generateKeyPairSync('ec', {
    namedCurve: 'prime256v1',
  });

  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });
  const keyPem = privateKey.export({ type: 'pkcs8', format: 'pem' });

  const serial = crypto.randomBytes(16);
  serial[0] = (serial[0] & 0x7f) | 0x01;

  // ecdsa-with-SHA256 (RFC 5758 omits NULL parameters)
  const sigAlg = derSeq([derOid('1.2.840.10045.4.3.2')]);

  const subject = derSeq([
    derSet([derSeq([derOid('2.5.4.3'), derUtf8String('WasmNX Local Dev')])]),
  ]);

  const now = Date.now();
  const notBefore = new Date(now - 5 * 60 * 1000);
  const notAfter = new Date(now + CERT_VALIDITY_DAYS * 24 * 60 * 60 * 1000);
  const validity = derSeq([derUtcTime(notBefore), derUtcTime(notAfter)]);

  const sanItems = [];
  for (const dns of dnsNames) {
    sanItems.push(derTag(0x82, Buffer.from(dns, 'ascii')));
  }
  for (const ip of ipAddrs) {
    const ipBuf = ipv4ToBuffer(ip);
    if (ipBuf) {
      sanItems.push(derTag(0x87, ipBuf));
    }
  }

  const extensions = derExplicit(
    3,
    derSeq([
      // BasicConstraints: CA:FALSE
      derExtension('2.5.29.19', derSeq([]), true),
      // KeyUsage: digitalSignature (bit 0)
      derExtension('2.5.29.15', derBitString(Buffer.from([0x80]), 7), true),
      // ExtendedKeyUsage: id-kp-serverAuth
      derExtension('2.5.29.37', derSeq([derOid('1.3.6.1.5.5.7.3.1')]), false),
      // SubjectAltName
      derExtension('2.5.29.17', derSeq(sanItems), false),
    ]),
  );

  const tbsCertificate = derSeq([
    derExplicit(0, derInt(Buffer.from([0x02]))), // v3
    derInt(serial),
    sigAlg,
    subject, // issuer == subject (self-signed)
    validity,
    subject,
    spkiDer,
    extensions,
  ]);

  const sigDer = crypto.sign('sha256', tbsCertificate, privateKey);
  const certDer = derSeq([tbsCertificate, sigAlg, derBitString(sigDer, 0)]);

  return {
    key: String(keyPem),
    cert: toPem('CERTIFICATE', certDer),
  };
}

function parseConfiguredSans() {
  const dnsNames = [...DEFAULT_DNS_NAMES];
  const ipAddrs = [...DEFAULT_IP_ADDRS];
  const extra = process.env.WASMNX_TLS_SANS;
  if (extra) {
    for (const raw of extra.split(',')) {
      const token = raw.trim();
      if (!token) continue;
      if (ipv4ToBuffer(token)) {
        if (!ipAddrs.includes(token)) ipAddrs.push(token);
      } else if (!dnsNames.includes(token)) {
        dnsNames.push(token);
      }
    }
  }
  return { dnsNames, ipAddrs };
}

function isExistingCertReusable(certPem, dnsNames, ipAddrs) {
  try {
    const x509 = new crypto.X509Certificate(certPem);
    const expiresAt = Date.parse(x509.validTo);
    if (!Number.isFinite(expiresAt)) return false;
    if (expiresAt - Date.now() < RENEW_BEFORE_DAYS * 24 * 60 * 60 * 1000) {
      return false;
    }
    const san = x509.subjectAltName ?? '';
    for (const dns of dnsNames) {
      if (!san.includes(`DNS:${dns}`)) return false;
    }
    for (const ip of ipAddrs) {
      if (!san.includes(`IP Address:${ip}`)) return false;
    }
    return true;
  } catch {
    return false;
  }
}

export function loadOrCreateDevHttpsOptions() {
  if (process.env.WASMNX_HTTPS === '0' || process.env.WASMNX_HTTPS === 'false') {
    return undefined;
  }

  const here = path.dirname(fileURLToPath(import.meta.url));
  const certDir = process.env.WASMNX_CERT_DIR || path.resolve(here, '..', '.certs');
  const keyPath = path.join(certDir, 'dev-key.pem');
  const certPath = path.join(certDir, 'dev-cert.pem');
  const { dnsNames, ipAddrs } = parseConfiguredSans();

  if (fs.existsSync(keyPath) && fs.existsSync(certPath)) {
    const key = fs.readFileSync(keyPath, 'utf8');
    const cert = fs.readFileSync(certPath, 'utf8');
    if (isExistingCertReusable(cert, dnsNames, ipAddrs)) {
      return { key, cert };
    }
  }

  const generated = generateSelfSignedCert(dnsNames, ipAddrs);
  try {
    fs.mkdirSync(certDir, { recursive: true, mode: 0o700 });
    fs.writeFileSync(keyPath, generated.key, { mode: 0o600 });
    fs.writeFileSync(certPath, generated.cert, { mode: 0o644 });
  } catch {
    // Fall back to in-memory cert if directory is read-only.
  }
  return generated;
}
