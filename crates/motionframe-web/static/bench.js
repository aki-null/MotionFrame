// MotionFrame web bench harness: CPU vs GPU flow engines in the browser.
//
// Runs the same generate on two workers, alternating so drift favors neither:
//   cpu  - the worker with WebGPU hidden, so FlowEngine::detect falls back.
//   auto - the worker as shipped (WebGPU when the browser grants an adapter).
// Times postMessage(Generate) -> Done, and the flow stage between its 0.1
// and 0.85 progress messages. Then diffs the two engines' outputs: identical
// flows mean the GPU path never ran.
//
// URL params:
//   worker  hashed worker dir under static/ (see crates/motionframe-web/.worker-dir), required
//   src     frame URL prefix; frame i loads `${src}${i+1 padded to 3}.tga`.
//           Omit for synthetic gradient frames (w, h).
//   n       frame count (default 100 with src, 64 synthetic)
//   skip    frame_skip (default 3)       loop  1|0 (default 1)
//   runs    timed runs per engine (default 5)   warmup  per engine (default 1)
//
// Results: the <pre id="out"> text, and document.title = BENCH:DONE|BENCH:ERROR.

const params = new URLSearchParams(location.search);
const WORKER_DIR = params.get('worker');
const SRC = params.get('src');
const N_FRAMES = parseInt(params.get('n') || (SRC ? '100' : '64'), 10);
const W = parseInt(params.get('w') || '256', 10);
const H = parseInt(params.get('h') || '256', 10);
const FRAME_SKIP = parseInt(params.get('skip') || '3', 10);
const IS_LOOP = (params.get('loop') || '1') === '1';
const RUNS = parseInt(params.get('runs') || '5', 10);
const WARMUP = parseInt(params.get('warmup') || '1', 10);
const ENGINES = ['cpu', 'auto'];

const statusEl = document.getElementById('status');
const outEl = document.getElementById('out');

function log(line) {
  console.log(line);
  outEl.textContent += line + '\n';
}
function setStatus(s, cls = '') {
  statusEl.textContent = s;
  statusEl.className = cls;
}

// Encode an RGBA frame as uncompressed TGA (type 2, top-down BGRA32).
function encodeTga(w, h, rgba) {
  const out = new Uint8Array(18 + w * h * 4);
  out[2] = 2;
  out[12] = w & 0xff; out[13] = (w >> 8) & 0xff;
  out[14] = h & 0xff; out[15] = (h >> 8) & 0xff;
  out[16] = 32;
  out[17] = 0x28;
  let p = 18;
  for (let i = 0; i < rgba.length; i += 4) {
    out[p++] = rgba[i + 2];
    out[p++] = rgba[i + 1];
    out[p++] = rgba[i + 0];
    out[p++] = rgba[i + 3];
  }
  return out;
}

// Synthetic gradient frames with horizontal motion.
function makeFrames(w, h, n) {
  const frames = [];
  for (let f = 0; f < n; f++) {
    const rgba = new Uint8Array(w * h * 4);
    let i = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        rgba[i++] = Math.min(255, ((x + f * 2) / w) * 255) | 0;
        rgba[i++] = ((y / h) * 255) | 0;
        rgba[i++] = 0;
        rgba[i++] = 255;
      }
    }
    frames.push({ name: `synth-${String(f).padStart(3, '0')}.tga`, bytes: encodeTga(w, h, rgba) });
  }
  return frames;
}

async function fetchFrames(src, n) {
  return Promise.all(
    Array.from({ length: n }, async (_, i) => {
      const url = `${src}${String(i + 1).padStart(3, '0')}.tga`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
      return { name: url.split('/').pop(), bytes: new Uint8Array(await res.arrayBuffer()) };
    }),
  );
}

// Matches flow_bench.rs: every frame analyzed, one output frame per step, and
// an atlas sized to fit them all (the default 8x8 overflows past 64 outputs).
// The slot count is calculate_required_frames(N_FRAMES, FRAME_SKIP).
// Unlisted fields take GenerateOptions::default() (serde(default)).
function makeOptions() {
  const slots = Math.ceil(N_FRAMES / (FRAME_SKIP + 1));
  const cols = Math.ceil(Math.sqrt(slots));
  return {
    frame_skip: FRAME_SKIP,
    atlas_dims: [cols, Math.ceil(slots / cols)],
    analyze_skipped_frames: true,
    is_loop: IS_LOOP,
  };
}

function spawnWorker(engine) {
  const url = new URL(`./${WORKER_DIR}/worker.js`, location.href).href;
  if (engine !== 'cpu') return new Worker(url, { type: 'module' });
  // Hide WebGPU before the worker module evaluates: static imports run in order.
  const js = (code) => URL.createObjectURL(new Blob([code], { type: 'text/javascript' }));
  const hide = js("Object.defineProperty(WorkerNavigator.prototype, 'gpu', { get: () => undefined });");
  return new Worker(js(`import ${JSON.stringify(hide)};\nimport ${JSON.stringify(url)};`), { type: 'module' });
}

// One generate. Resolves total ms, flow-stage ms, and the Done payload.
function runOnce(worker, frames, options) {
  return new Promise((resolve, reject) => {
    const t0 = performance.now();
    let flowStart = null;
    let flowEnd = null;
    const onMsg = (ev) => {
      const m = ev.data;
      if (!m || !m.type) return;
      if (m.type === 'Progress') {
        const stage = m.data && m.data.Stage;
        if (stage && stage.name === 'Computing flow') {
          const t = performance.now();
          if (flowStart === null) flowStart = t;
          if (Math.abs(stage.fraction - 0.85) < 1e-6) flowEnd = t;
        }
      } else if (m.type === 'Done') {
        worker.removeEventListener('message', onMsg);
        resolve({ total: performance.now() - t0, flow: flowEnd - flowStart, done: m });
      } else if (m.type === 'Error' || m.type === 'Cancelled') {
        worker.removeEventListener('message', onMsg);
        reject(new Error(m.data || m.type));
      }
    };
    worker.addEventListener('message', onMsg);
    worker.postMessage({ type: 'Generate', frames, options });
  });
}

function summary(values) {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  const median = n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  return `median ${median.toFixed(0)} ms, range ${s[0].toFixed(0)}..${s[n - 1].toFixed(0)} ms (n=${n})`;
}

// Mean and max end-point error in pixels between two Done payloads' flows,
// plus the motion atlas byte diff. Flows are in normalized units.
function compare(a, b) {
  const dims = a.flow_dims;
  let offset = 0;
  let sum = 0;
  let max = 0;
  let count = 0;
  for (let f = 0; f < dims.length; f += 2) {
    const [w, h] = [dims[f], dims[f + 1]];
    for (let i = 0; i < w * h; i++, offset += 2) {
      const err = Math.hypot((a.flow_data[offset] - b.flow_data[offset]) * w,
        (a.flow_data[offset + 1] - b.flow_data[offset + 1]) * h);
      sum += err;
      max = Math.max(max, err);
      count++;
    }
  }
  let atlasMax = 0;
  let atlasDiffering = 0;
  for (let i = 0; i < a.motion.length; i++) {
    const d = Math.abs(a.motion[i] - b.motion[i]);
    atlasMax = Math.max(atlasMax, d);
    if (d) atlasDiffering++;
  }
  const colorEqual = a.color.length === b.color.length && a.color.every((v, i) => v === b.color[i]);
  return { mean: sum / Math.max(count, 1), max, flows: dims.length / 2, atlasMax, atlasDiffering,
    atlasBytes: a.motion.length, colorEqual };
}

async function main() {
  document.title = 'BENCH:STARTING';
  if (!WORKER_DIR) throw new Error('missing ?worker=worker-<hash> (see crates/motionframe-web/.worker-dir)');
  log(`crossOriginIsolated: ${self.crossOriginIsolated}, hardwareConcurrency: ${navigator.hardwareConcurrency}`);
  const adapter = navigator.gpu && (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }));
  const info = adapter && adapter.info;
  log(`page WebGPU adapter: ${info ? `${info.vendor} ${info.architecture} ${info.description}` : 'none'}`);

  setStatus('loading frames…');
  const frames = SRC ? await fetchFrames(SRC, N_FRAMES) : makeFrames(W, H, N_FRAMES);
  const options = makeOptions();
  log(`frames: ${frames.length} from ${SRC || `synthetic ${W}x${H}`}, options ${JSON.stringify(options)}`);

  const workers = Object.fromEntries(ENGINES.map((e) => [e, spawnWorker(e)]));
  const first = {};
  for (const e of ENGINES) {
    for (let i = 0; i < WARMUP; i++) {
      setStatus(`warmup ${e} ${i + 1}/${WARMUP}…`);
      const r = await runOnce(workers[e], frames, options);
      first[e] ??= r.done;
      log(`warmup ${e}: total ${r.total.toFixed(0)} ms, flow ${r.flow.toFixed(0)} ms`);
    }
  }

  const samples = Object.fromEntries(ENGINES.map((e) => [e, { total: [], flow: [] }]));
  for (let i = 0; i < RUNS; i++) {
    for (const e of ENGINES) {
      setStatus(`run ${i + 1}/${RUNS} ${e}…`);
      const r = await runOnce(workers[e], frames, options);
      first[e] ??= r.done;
      samples[e].total.push(r.total);
      samples[e].flow.push(r.flow);
      log(`run ${i + 1} ${e}: total ${r.total.toFixed(0)} ms, flow ${r.flow.toFixed(0)} ms`);
    }
    document.title = `BENCH:RUNNING:${i + 1}/${RUNS}`;
  }

  log('');
  for (const e of ENGINES) {
    log(`${e} total: ${summary(samples[e].total)}`);
    log(`${e} flow:  ${summary(samples[e].flow)}`);
  }
  const c = compare(first.cpu, first.auto);
  log(`auto-vs-cpu flow EPE px over ${c.flows} flows: mean ${c.mean.toExponential(2)}, max ${c.max.toExponential(2)}`);
  log(`motion atlas: ${c.atlasDiffering}/${c.atlasBytes} bytes differ, max ${c.atlasMax}; color atlas identical: ${c.colorEqual}`);
  log(c.max > 0 ? 'auto engine output differs from CPU: GPU path ran' : 'auto engine output identical to CPU: GPU path did NOT run');

  setStatus('done', 'ok');
  document.title = 'BENCH:DONE';
  Object.values(workers).forEach((w) => w.terminate());
}

main().catch((e) => {
  console.error(e);
  log(`error: ${e.message || e}`);
  setStatus(`error: ${e.message || e}`, 'bad');
  document.title = `BENCH:ERROR:${e.message || e}`;
});
