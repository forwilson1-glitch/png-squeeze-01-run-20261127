// PNG squeeze: losslessly recompress 1280x720 RGBA screenshots as small as possible.
// Strategy: decode the stored PNG, analyse the pixels, pick the smallest exact
// representation (grey / palette with tRNS / grey+alpha / RGB / RGBA, with a single
// transparent colour via tRNS where that applies), then try the fixed filters
// None, Sub, Up and Paeth, deflate each at level 9 / memLevel 8, and keep the
// smallest. Palette entries are ordered by luminance so neighbouring colours get
// neighbouring indices and the filters can work; a frequency-ordered palette with
// filter None is tried as well. Choice is by measured size, never by the clock:
// no clock, no environment, no randomness — the same input yields the same bytes.
import { inflateSync, deflateSync } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---- CRC-32 (ISO 3309, PNG's) ----
const CRC_TABLE: Int32Array = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes: Uint8Array, start: number, end: number): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

// ---- PNG chunk assembly ----
const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length);
  out[4] = type.charCodeAt(0);
  out[5] = type.charCodeAt(1);
  out[6] = type.charCodeAt(2);
  out[7] = type.charCodeAt(3);
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}

function pngOf(chunks: Array<[string, Uint8Array]>): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    out.set(chunk(type, data), at);
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

// ---- PNG decoding (to RGBA) ----
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

interface Decoded {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function decodePng(bytes: Uint8Array): Decoded {
  if (bytes.length < 8) throw new Error('not a PNG');
  for (let i = 0; i < 8; i++) if (bytes[i] !== SIGNATURE[i]) throw new Error('bad PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let colourType = -1;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) throw new Error('bytes after IEND');
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (at + 12 + len > bytes.length) throw new Error('truncated chunk');
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) throw new Error(type + ' CRC mismatch');
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported IHDR');
      colourType = data[9];
      if (!(colourType in CHANNELS)) throw new Error('unsupported colour type ' + colourType);
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      ended = true;
    } else {
      throw new Error('unexpected chunk ' + type);
    }
  }
  if (!ended || idat.length === 0) throw new Error('missing IEND or IDAT');
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  if (raw.length !== expected) throw new Error('IDAT inflates to ' + raw.length + ', expected ' + expected);
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) throw new Error('bad filter type ' + ft);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = (palette as Uint8Array).length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = (palette as Uint8Array)[e * 3];
      lut[e * 4 + 1] = (palette as Uint8Array)[e * 3 + 1];
      lut[e * 4 + 2] = (palette as Uint8Array)[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---- Representation choice ----
// Grey is checked before palette: a grey image's sample values carry the brightness
// structure the filters exploit, while a palette's arbitrary indices destroy it.
interface Variant {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: number[]; // filter types to try for this variant
}

const LUMINANCE = (key: number): number =>
  0.299 * ((key >>> 24) & 0xff) + 0.587 * ((key >>> 16) & 0xff) + 0.114 * ((key >>> 8) & 0xff);

function paletteVariant(keys: number[], freq: Map<number, number>, rgba: Uint8Array, n: number, order: 'lum' | 'freq', filters: number[]): Variant {
  const entries = [...keys];
  if (order === 'lum') entries.sort((x, y) => LUMINANCE(x) - LUMINANCE(y) || x - y);
  else entries.sort((x, y) => (freq.get(y) as number) - (freq.get(x) as number) || x - y);
  const indexOf = new Map<number, number>();
  const plte = new Uint8Array(entries.length * 3);
  const alpha = new Uint8Array(entries.length);
  entries.forEach((key, i) => {
    indexOf.set(key, i);
    plte[i * 3] = (key >>> 24) & 0xff;
    plte[i * 3 + 1] = (key >>> 16) & 0xff;
    plte[i * 3 + 2] = (key >>> 8) & 0xff;
    alpha[i] = key & 0xff;
  });
  const samples = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    samples[i] = indexOf.get((rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3]) as number;
  }
  let trns: Uint8Array | null = null;
  let last = entries.length - 1;
  while (last > 0 && alpha[last] === 255) last--;
  if (alpha[last] !== 255) trns = alpha.subarray(0, last + 1);
  return { colourType: 3, bpp: 1, samples, plte, trns, filters };
}

function variantsOf(rgba: Uint8Array, width: number, height: number): Variant[] {
  const n = width * height;
  // One pass: distinct colours (capped at 257), grey flag, alpha stats.
  const colours = new Set<number>();
  let grey = true;
  let allOpaque = true;
  let binaryAlpha = true;
  let transparentRgb = -1; // the single RGB seen with alpha 0, or -2 if more than one
  let transparentGrey = -1;
  for (let d = 0; d < n * 4; d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (colours.size <= 256) colours.add((r << 24) | (g << 16) | (b << 8) | a);
    if (grey && (r !== g || g !== b)) grey = false;
    if (a !== 255) {
      allOpaque = false;
      if (a !== 0) binaryAlpha = false;
      else {
        const rgb = (r << 16) | (g << 8) | b;
        if (transparentRgb === -1) transparentRgb = rgb;
        else if (transparentRgb !== rgb) transparentRgb = -2;
        if (transparentGrey === -1) transparentGrey = r;
        else if (transparentGrey !== r) transparentGrey = -2;
      }
    }
  }

  // Grey: sample values are the brightness itself, so filters work on real structure.
  if (grey) {
    if (allOpaque) {
      const samples = new Uint8Array(n);
      for (let i = 0, d = 0; i < n; i++, d += 4) samples[i] = rgba[d];
      return [{ colourType: 0, bpp: 1, samples, plte: null, trns: null, filters: [0, 1, 2, 4] }];
    }
    if (binaryAlpha && transparentGrey >= 0) {
      const samples = new Uint8Array(n);
      for (let i = 0, d = 0; i < n; i++, d += 4) samples[i] = rgba[d];
      return [{ colourType: 0, bpp: 1, samples, plte: null, trns: new Uint8Array([0, transparentGrey]), filters: [0, 1, 2, 4] }];
    }
    const samples = new Uint8Array(n * 2);
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      samples[s] = rgba[d];
      samples[s + 1] = rgba[d + 3];
    }
    return [{ colourType: 4, bpp: 2, samples, plte: null, trns: null, filters: [0, 1, 2, 4] }];
  }

  // Palette: at most 256 distinct colours. Luminance order for the filters, and a
  // frequency-ordered variant tried with filter None (best for flat runs).
  if (colours.size <= 256) {
    const freq = new Map<number, number>();
    for (let d = 0; d < n * 4; d += 4) {
      const key = (rgba[d] << 24) | (rgba[d + 1] << 16) | (rgba[d + 2] << 8) | rgba[d + 3];
      freq.set(key, (freq.get(key) ?? 0) + 1);
    }
    const keys = [...freq.keys()];
    return [
      paletteVariant(keys, freq, rgba, n, 'lum', [0, 1, 2, 4]),
      paletteVariant(keys, freq, rgba, n, 'freq', [0]),
    ];
  }

  // Opaque colour: RGB.
  if (allOpaque) {
    const samples = new Uint8Array(n * 3);
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      samples[s] = rgba[d];
      samples[s + 1] = rgba[d + 1];
      samples[s + 2] = rgba[d + 2];
    }
    return [{ colourType: 2, bpp: 3, samples, plte: null, trns: null, filters: [0, 1, 2, 4] }];
  }

  // Binary alpha with one transparent colour: RGB + tRNS.
  if (binaryAlpha && transparentRgb >= 0) {
    const samples = new Uint8Array(n * 3);
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      samples[s] = rgba[d];
      samples[s + 1] = rgba[d + 1];
      samples[s + 2] = rgba[d + 2];
    }
    const trns = new Uint8Array(6);
    trns[1] = (transparentRgb >>> 16) & 0xff;
    trns[3] = (transparentRgb >>> 8) & 0xff;
    trns[5] = transparentRgb & 0xff;
    return [{ colourType: 2, bpp: 3, samples, plte: null, trns, filters: [0, 1, 2, 4] }];
  }

  // Full RGBA.
  return [{ colourType: 6, bpp: 4, samples: rgba, plte: null, trns: null, filters: [0, 1, 2, 4] }];
}

// ---- Fixed-filter encoding of one row set ----
function filterFixed(samples: Uint8Array, width: number, height: number, bpp: number, type: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const dst = y * (stride + 1);
    raw[dst] = type;
    const out = raw.subarray(dst + 1, dst + 1 + stride);
    if (type === 0) {
      out.set(cur);
    } else if (type === 1) {
      for (let i = 0; i < stride; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
    } else if (type === 2) {
      if (prev === null) out.set(cur);
      else for (let i = 0; i < stride; i++) out[i] = cur[i] - prev[i];
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? cur[i - bpp] : 0;
        const b = prev === null ? 0 : prev[i];
        const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
        out[i] = cur[i] - paeth(a, b, c);
      }
    }
  }
  return raw;
}

// ---- Encode one image: try the candidates, keep the smallest deflate ----
// Each (variant, filter) is deflated with both the default and the filtered
// strategy (the filtered strategy wins clearly on some rich images); the winner's
// filtered data is then retried once at memLevel 9, which occasionally wins by a
// few dozen bytes. Selection is by measured size only.
function encodePng(rgba: Uint8Array, width: number, height: number): Uint8Array {
  let bestVariant: Variant | null = null;
  let bestFiltered: Uint8Array | null = null;
  let bestCompressed: Uint8Array | null = null;
  let bestStrategy = 0;
  for (const variant of variantsOf(rgba, width, height)) {
    for (const type of variant.filters) {
      const filtered = filterFixed(variant.samples, width, height, variant.bpp, type);
      for (const strategy of [0, 1]) {
        const compressed = deflateSync(filtered, { level: 9, memLevel: 8, strategy });
        if (bestCompressed === null || compressed.length < bestCompressed.length) {
          bestVariant = variant;
          bestFiltered = filtered;
          bestCompressed = compressed;
          bestStrategy = strategy;
        }
      }
    }
  }
  const retry = deflateSync(bestFiltered as Uint8Array, { level: 9, memLevel: 9, strategy: bestStrategy });
  if (retry.length < (bestCompressed as Uint8Array).length) bestCompressed = retry;
  const rep = bestVariant as Variant;
  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrOf(width, height, rep.colourType)]];
  if (rep.plte !== null) chunks.push(['PLTE', rep.plte]);
  if (rep.trns !== null) chunks.push(['tRNS', rep.trns]);
  chunks.push(['IDAT', new Uint8Array(bestCompressed as Uint8Array)]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---- Main: one set of 8 screenshots ----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const { width, height, rgba } = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), encodePng(rgba, width, height));
}
