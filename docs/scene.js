// The moving background. One cloud of dots takes different shapes:
//   s.to("chest", {heat, zoom})   a breathing rib cage, lungs warm when heat is 1
//   s.to("mix", {ratio})          500 training images, orange = pneumonia
// s.at((width, height, shape) => ({x, y, size})) says where it sits, in pixels.
function scene(canvas) {
  const TAU = Math.PI * 2, g = canvas.getContext("2d"), still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const rnd = (a = 1) => (Math.random() + Math.random() + Math.random() - 1.5) / 1.5 * a;

  // ---- the rib cage: x, y, z, brightness, part (0 bone, 1 lung, 2 spot)
  const body = [], add = (x, y, z, a, part = 0) => body.push([x, y, z, a, part]);
  const wide = t => 0.34 + 0.42 * Math.sin(Math.PI * (0.12 + 0.55 * t));
  for (let i = 0; i < 10; i++) {
    const t = i / 9, w = wide(t), end = i < 7 ? 2.65 : 2.65 - (i - 6) * 0.42;
    for (const side of [-1, 1]) for (let k = 0; k < 360; k++) {
      const a = Math.random() * end;
      add(side * w * Math.sin(a) + rnd(0.016), -0.8 + 1.35 * t + 0.3 * Math.sin(a * 0.58) + rnd(0.026), -0.62 * w * Math.cos(a) + rnd(0.016), 0.95);
    }
  }
  for (let v = 0; v < 15; v++) for (let k = 0; k < 74; k++) add(rnd(0.075), -1.02 + v * 0.145 + rnd(0.045), -0.4 + rnd(0.06), 0.7);
  for (let k = 0; k < 400; k++) add(rnd(0.06), -0.52 + Math.random() * 0.66, 0.42 + rnd(0.02), 0.6);
  for (const side of [-1, 1]) for (let k = 0; k < 280; k++) {
    const u = Math.random();
    add(side * (0.07 + 0.68 * u), -0.72 - 0.16 * u + 0.02 * Math.sin(u * TAU) + rnd(0.02), 0.32 - 0.3 * u + rnd(0.02), 0.75);
  }
  for (const side of [-1, 1]) for (let k = 0; k < 900; k++) {
    const a = Math.random() * TAU, b = Math.acos(2 * Math.random() - 1), r = Math.cbrt(Math.random());
    add(side * (0.34 + 0.24 * r * Math.sin(b) * Math.cos(a)), -0.08 + 0.62 * r * Math.cos(b), 0.24 * r * Math.sin(b) * Math.sin(a), 0.22, 1);
  }
  for (let k = 0; k < 420; k++) add(0.36 + rnd(0.17), 0.2 + rnd(0.17), 0.05 + rnd(0.15), 0.12, 2);
  const N = body.length;

  // ---- which of the 500 dots turns orange first, and which dot each particle joins
  const order = [...Array(500).keys()].map(i => [Math.sin(i * 127.1 + 3) * 43758.5 % 1, i]).sort((a, b) => a[0] - b[0]);
  const rank = new Int16Array(500); order.forEach(([, i], r) => rank[i] = r);
  const joins = Int16Array.from({ length: N }, () => Math.random() * 500);

  const F = () => new Float32Array(N), x = F(), y = F(), z = F(), a = F(), h = F(), X = F(), Y = F(), Z = F(), A = F(), H = F(), glow = F(), rate = F();
  for (let i = 0; i < N; i++) {
    const t = Math.random() * TAU, r = 1.2 + Math.random() * 2.4;
    x[i] = Math.cos(t) * r; y[i] = Math.sin(t) * r; z[i] = rnd(1.5); rate[i] = 1.6 + Math.random() * 3.4;
  }
  let shape = "chest", opt = {}, where = (w, h) => ({ x: w / 2, y: h / 2, size: h * 0.4 }), W = 0, Hh = 0, goal = null, at = null;
  let flat = 0, mx = 0, sway = 0, seen = true, frame = 0, last = 0, clock = 0, run = 0, ripple = null, busy = 0;

  function aim() {
    if (shape === "mix") {
      const sick = Math.round(4000 / (1 + (opt.ratio || 1)) / 8);
      for (let i = 0; i < N; i++) {
        const d = joins[i], t = Math.random() * TAU, r = Math.sqrt(Math.random()) * 0.031;
        X[i] = (d % 25 - 12) * 0.094 + Math.cos(t) * r; Y[i] = ((d / 25 | 0) - 9.5) * 0.094 + Math.sin(t) * r; Z[i] = 0;
        H[i] = rank[d] < sick ? 1 : 0; A[i] = H[i] ? 0.95 : 0.4;
      }
    } else for (let i = 0; i < N; i++) {
      const p = body[i], hot = p[4] === 1 && opt.heat;
      X[i] = p[0]; Y[i] = p[1]; Z[i] = p[2]; A[i] = hot ? 0.6 : p[4] === 2 && opt.zoom ? 0.6 : p[3]; H[i] = p[4] === 2 || hot ? 1 : 0;
    }
  }
  function resize() {
    const d = Math.min(devicePixelRatio || 1, 2);
    W = canvas.clientWidth; Hh = canvas.clientHeight;
    if (!W || !Hh) return;
    canvas.width = W * d; canvas.height = Hh * d; g.setTransform(d, 0, 0, d, 0, 0);
    goal = where(W, Hh, shape); at = { ...goal };
    if (still) settle(); else draw(0);
  }
  function settle() { x.set(X); y.set(Y); z.set(Z); a.set(A); h.set(H); flat = shape === "mix" ? 1 : 0; at = { ...goal }; clock = run = 3.5; draw(1); }
  function draw(dt) {
    g.clearRect(0, 0, W, Hh);
    sway += (mx - sway) * 0.04;
    const yaw = (0.42 * Math.sin(clock * 0.28) + sway * 0.35) * (1 - 0.85 * flat), c = Math.cos(yaw), n = Math.sin(yaw);
    const breath = 1 + 0.028 * Math.sin(clock * 1.25) * (1 - flat), line = -1.2 + (run % 7) / 7 * 2.7;
    const dot = Math.max(1.2, Math.min(at.size, 520) / 200) * (1 + 0.35 * flat);
    if (ripple) { ripple.r += dt * 520; if (ripple.r > Math.max(W, Hh)) ripple = null; }
    for (let pass = 0; pass < 2; pass++) {
      g.fillStyle = pass ? "#ff7a2e" : "#a9dcf2";
      for (let i = 0; i < N; i++) {
        if ((h[i] > 0.5 ? 1 : 0) !== pass) continue;
        const near = Math.max(0, 1 - Math.abs(y[i] - line) * 9) * (1 - flat);
        glow[i] = Math.max(near, glow[i] - dt * (pass ? 0.24 : 1.6));
        const bx = x[i] * breath, bz = z[i] * breath, k = 3.4 / (3.4 - (bz * c - bx * n));
        let px = at.x + (bx * c + bz * n) * k * at.size, py = at.y + y[i] * k * at.size, lift = glow[i];
        if (px < -9 || py < -9 || px > W + 9 || py > Hh + 9) continue;
        if (ripple) {
          const dx = px - ripple.x, dy = py - ripple.y, q = Math.hypot(dx, dy) || 1, e = 1 - Math.abs(q - ripple.r) / 60;
          if (e > 0) { px += dx / q * e * 16; py += dy / q * e * 16; lift = Math.max(lift, e); }
        }
        g.globalAlpha = Math.max(0, Math.min(1, a[i] * (0.35 + 0.65 * (k - 0.75) / 0.6 + 0.35 * flat) + lift * (pass ? 0.8 : 0.5)));
        const r = dot * k * (1 + lift * (pass ? 0.9 : 0.5));
        g.fillRect(px, py, r, r);
      }
    }
    const half = at.size * 1.15, fade = g.createLinearGradient(at.x - half, 0, at.x + half, 0);
    fade.addColorStop(0, "#a9dcf200"); fade.addColorStop(0.5, "#a9dcf2"); fade.addColorStop(1, "#a9dcf200");
    g.globalAlpha = Math.max(0, 0.5 * (1 - flat) * Math.min(1, (line + 1.2) * 4, (1.5 - line) * 4));
    g.fillStyle = fade; g.fillRect(at.x - half, at.y + line * at.size, half * 2, 1);
    g.globalAlpha = 1;
  }
  function tick(now) {
    const dt = Math.min(0.05, (now - last) / 1000); last = now; clock += dt; run += dt * (busy ? 4 : 1);
    for (let i = 0; i < N; i++) {
      const k = 1 - Math.exp(-dt * rate[i]);
      x[i] += (X[i] - x[i]) * k; y[i] += (Y[i] - y[i]) * k; z[i] += (Z[i] - z[i]) * k; a[i] += (A[i] - a[i]) * k; h[i] += (H[i] - h[i]) * k;
    }
    const k = 1 - Math.exp(-dt * 3);
    flat += ((shape === "mix" ? 1 : 0) - flat) * k;
    if (goal) for (const j of ["x", "y", "size"]) at[j] += (goal[j] - at[j]) * k;
    if (at) draw(dt);
    frame = requestAnimationFrame(tick);
  }
  function wake() {
    cancelAnimationFrame(frame);
    if (seen && !still && !document.hidden) { last = performance.now(); frame = requestAnimationFrame(tick); }
  }
  aim();
  new ResizeObserver(resize).observe(canvas); resize();
  new IntersectionObserver(e => { seen = e[0].isIntersecting; wake(); }).observe(canvas);
  document.addEventListener("visibilitychange", wake);
  addEventListener("pointermove", e => { mx = e.clientX / innerWidth * 2 - 1; }, { passive: true });
  addEventListener("pointerdown", e => {
    const b = canvas.getBoundingClientRect();
    if (!still && e.clientY < b.bottom) ripple = { x: e.clientX - b.left, y: e.clientY - b.top, r: 0 };
  }, { passive: true });

  // The sheet's top edge is a diaphragm: two domes that rise and fall with the breathing.
  for (const s of document.querySelectorAll("svg.edge")) {
    s.setAttribute("viewBox", "0 0 100 10"); s.setAttribute("preserveAspectRatio", "none");
    s.innerHTML = '<path fill="#6fa9c4" opacity=".45"/><path/>';
    const wave = () => [...s.children].forEach((p, i) => {
      const b = Math.sin(clock * 1.25 - 0.5 * i), l = (i ? 3.4 : 1.6) + b * 0.9, r = (i ? 2.4 : 0.8) + b * 0.9;
      p.setAttribute("d", `M0 9C8 ${l + 2} 16 ${l} 26 ${l}S41 6.9 50 6.9S64 ${r} 74 ${r}S92 ${r + 2} 100 9V10.2H0Z`);
    });
    wave(); if (!still) setInterval(() => document.hidden || wave(), 40);
  }
  const again = () => { if (W && Hh) { goal = where(W, Hh, shape); if (still) settle(); } };
  return {
    to(name, o = {}) { shape = name; opt = o; aim(); again(); },
    at(f) { where = f; if (W && Hh) { goal = f(W, Hh, shape); at = { ...goal }; if (still) settle(); } },
    busy(v) { busy = v; }
  };
}
