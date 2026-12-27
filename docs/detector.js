// Pneumonia detector that runs in the visitor's browser. No image is ever sent anywhere.
// Model: TorchXRayVision densenet121-res224-rsna (CC BY 4.0). See model/CREDITS.md.
const Detector = (() => {
  const SIZE = 224, PARTS = 3, BYTES = 7636610, CUT = 0.13486601412296295;
  const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  let ready = null;

  function script() {
    return new Promise((ok, no) => {
      const s = Object.assign(document.createElement("script"), { src: ORT + "ort.wasm.min.js", crossOrigin: "anonymous",
        integrity: "sha384-tNxIwEqSlcdvKtUte98AsccPbDKM958LBXB/+3BLS42TTihXHKTWgdqPqXI/lot8", onload: ok, onerror: () => no(new Error("offline")) });
      document.head.append(s);
    });
  }
  async function open(progress) {
    let got = 0;
    const load = async i => {
      const r = await fetch(`model/part${i}.bin`);
      if (!r.ok) throw new Error("offline");
      const chunks = [], reader = r.body.getReader();
      for (;;) { const { done, value } = await reader.read(); if (done) break; chunks.push(value); got += value.length; progress(Math.min(1, got / BYTES)); }
      return chunks;
    };
    const [parts] = await Promise.all([Promise.all([...Array(PARTS).keys()].map(load)), script()]);
    const all = new Uint8Array(BYTES); let at = 0;
    for (const c of parts.flat()) { all.set(c, at); at += c.length; }
    if (at !== BYTES) throw new Error("offline");
    ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = ORT;
    return ort.InferenceSession.create(all, { executionProviders: ["wasm"] });
  }
  const start = (progress = () => {}) => ready ||= open(progress).catch(e => { console.error(e); ready = null; throw new Error("offline"); });

  // Same steps the model was trained with: gray, center square, 224 x 224, range -1024 to 1024.
  function prepare(img) {
    const side = Math.min(img.width, img.height), n = Math.min(side, 2000);
    const c = Object.assign(document.createElement("canvas"), { width: n, height: n }), g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "#000"; g.fillRect(0, 0, n, n); g.imageSmoothingQuality = "high";
    g.drawImage(img, (img.width - side) >> 1, (img.height - side) >> 1, side, side, 0, 0, n, n);
    const d = g.getImageData(0, 0, n, n).data, gray = new Float32Array(n * n); let color = 0;
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
      gray[i] = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
      color += Math.max(d[p], d[p + 1], d[p + 2]) - Math.min(d[p], d[p + 1], d[p + 2]);
    }
    return { canvas: c, color: color / gray.length, x: shrink(gray, n).map(v => (v / 255 * 2 - 1) * 1024) };
  }
  function shrink(a, n) {                          // average the pixels under each cell, like the model's own loader
    const k = n / SIZE, cells = [...Array(SIZE).keys()].map(i => {
      const from = i * k, to = (i + 1) * k, list = [];
      for (let p = Math.floor(from); p < Math.min(n, Math.ceil(to)); p++) list.push([p, (Math.min(p + 1, to) - Math.max(p, from)) / k]);
      return list;
    });
    const rows = new Float32Array(n * SIZE), out = new Float32Array(SIZE * SIZE);
    for (let y = 0; y < n; y++) for (let x = 0; x < SIZE; x++) for (const [p, w] of cells[x]) rows[y * SIZE + x] += a[y * n + p] * w;
    for (let y = 0; y < SIZE; y++) for (const [p, w] of cells[y]) for (let x = 0; x < SIZE; x++) out[y * SIZE + x] += rows[p * SIZE + x] * w;
    return out;
  }
  // Orange layer over the areas that pushed the score up (class activation map, 7 x 7, smoothed).
  function heat(cam) {
    const top = Math.max(...cam); if (top <= 0) return null;
    const s = Object.assign(document.createElement("canvas"), { width: 7, height: 7 }), g = s.getContext("2d"), px = g.createImageData(7, 7);
    cam.forEach((v, i) => px.data.set([255, 105, 20, 235 * Math.max(0, (v / top - 0.15) / 0.85)], i * 4));
    g.putImageData(px, 0, 0);
    const c = Object.assign(document.createElement("canvas"), { width: 700, height: 700 }), h = c.getContext("2d");
    h.imageSmoothingQuality = "high"; h.drawImage(s, 0, 0, 700, 700);
    return c.toDataURL();
  }
  async function scan(file, progress) {
    const img = await createImageBitmap(file), p = prepare(img);
    if (p.color > 12) return { color: true };
    const net = await start(progress);
    const out = await net.run({ x: new ort.Tensor("float32", p.x, [1, 1, SIZE, SIZE]) });
    const raw = 1 / (1 + Math.exp(-out.logit.data[0]));
    // Rescaled the way TorchXRayVision does it, so 0.5 is the cutoff its authors picked.
    const score = raw < CUT ? raw / (2 * CUT) : 1 - (1 - raw) / (2 * (1 - CUT));
    return { score, cutoff: 0.5, flagged: score > 0.5, image: p.canvas.toDataURL("image/jpeg", 0.9), heat: heat([...out.cam.data]) };
  }
  return { start, scan, label: "Online scanner (TorchXRayVision RSNA)" };
})();
