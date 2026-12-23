'use strict';
/* Dibujo animado de una simulación. Cada mapa tiene su propio estado. */
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const TRAFFIC = ['#31476a', '#f2b84b', '#ff6f61', '#d9468f'];

function createMapView(canvas, { stepSeconds, pad = { x: 70, y: 150, shift: -8 } }) {
  const ctx = canvas.getContext('2d');
  const view = { showPhi: false, update, clear: () => { state = null; ctx.clearRect(0, 0, W, H); } };
  let state = null, prev = null, stateAt = 0, tween = 500;
  let effects = [], born = new Map(), lastEvent = '';

  /* ── geometría ─────────────────────────────────────────── */
  let W = 0, H = 0, cell = 0, ox = 0, oy = 0;
  function layout() {
    const r = canvas.getBoundingClientRect();
    W = r.width; H = r.height;
    canvas.width = W * devicePixelRatio; canvas.height = H * devicePixelRatio;
    ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  }
  new ResizeObserver(layout).observe(canvas);
  const P = ([x, y]) => [ox + x * cell, oy + (state.grid_size - 1 - y) * cell];
  const line = pts => { ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(...p) : ctx.moveTo(...p)); ctx.stroke(); };
  const dot = (p, r) => { ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 7); };
  const ease = k => k < .5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;

  /* posición animada: recorre las esquinas por las que pasó */
  function courierAt(d, k) {
    const before = prev && prev.deliverers[d.id];
    if (!before || k >= 1) return d.pos;
    const pts = [before.pos];
    const passed = before.route.findIndex((n, i) => i > 0 && d.route[0] && n[0] === d.route[0][0] && n[1] === d.route[0][1]);
    if (passed > 0) pts.push(...before.route.slice(1, passed + 1));
    pts.push(d.pos);
    const lens = pts.slice(1).map((p, i) => Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]));
    let left = ease(k) * lens.reduce((a, b) => a + b, 0);
    for (let i = 0; i < lens.length; i++) {
      if (left <= lens[i] && lens[i] > 0) {
        const t = left / lens[i];
        return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t];
      }
      left -= lens[i];
    }
    return d.pos;
  }

  /* ── dibujo ────────────────────────────────────────────── */
  function draw(now) {
    requestAnimationFrame(draw);
    if (!state || !W) return;
    const gs = state.grid_size, anim = reduced ? 0 : now;
    const size = Math.max(120, Math.min(W - pad.x, H - pad.y));
    cell = size / (gs - 1); ox = (W - size) / 2; oy = (H - size) / 2 + pad.shift;
    const k = reduced ? 1 : Math.min(1, (now - stateAt) / tween);
    ctx.clearRect(0, 0, W, H);

    // manzanas
    ctx.fillStyle = 'rgba(106,183,255,.045)';
    for (let x = 0; x < gs - 1; x++) for (let y = 0; y < gs - 1; y++) {
      const [px, py] = P([x, y + 1]);
      ctx.beginPath(); ctx.roundRect(px + 9, py + 9, cell - 18, cell - 18, 8); ctx.fill();
    }

    // calles
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    for (const [ax, ay, bx, by, s] of state.edges) {
      const pts = [P([ax, ay]), P([bx, by])];
      ctx.strokeStyle = TRAFFIC[s]; ctx.lineWidth = s ? 4 : 3;
      ctx.globalAlpha = s ? .9 : 1;
      ctx.setLineDash(s === 3 ? [3, 7] : []);
      line(pts);
    }
    ctx.setLineDash([]); ctx.globalAlpha = 1;

    if (view.showPhi) for (const [ax, ay, bx, by, v] of state.pheromones) {
      ctx.strokeStyle = `rgba(242,184,75,${v * (.35 + .15 * Math.sin(anim / 400))})`;
      ctx.lineWidth = 10; line([P([ax, ay]), P([bx, by])]);
    }

    ctx.fillStyle = '#4a628a';
    state.nodes.forEach(n => { dot(P(n), 3); ctx.fill(); });

    // rutas con trazo en movimiento
    const where = state.deliverers.map(d => courierAt(d, k));
    state.deliverers.forEach((d, i) => {
      if (d.route.length < 2) return;
      ctx.strokeStyle = d.color; ctx.lineWidth = 2.5; ctx.globalAlpha = .85;
      ctx.setLineDash([2, 9]); ctx.lineDashOffset = -anim / 45;
      line([P(where[i]), ...d.route.slice(1).map(P)]);
    });
    ctx.setLineDash([]); ctx.globalAlpha = 1;

    // pedidos
    for (const o of state.orders) {
      const age = Math.max(0, Math.min(1, (now - born.get(o.id)) / 450));
      const grow = reduced ? 1 : Math.max(0, 1 + 2.7 * (age - 1) ** 3 + 1.7 * (age - 1) ** 2);
      const a = P(o.origin), b = P(o.dest);
      const pulse = (anim / 1200 + o.id * .3) % 1;
      ctx.strokeStyle = `rgba(106,183,255,${.6 * (1 - pulse)})`; ctx.lineWidth = 2;
      dot(a, 8 + pulse * 14); ctx.stroke();
      ctx.strokeStyle = '#6ab7ff'; ctx.lineWidth = 3; ctx.fillStyle = '#08111f';
      dot(a, 7 * grow); ctx.fill(); ctx.stroke();
      ctx.save(); ctx.translate(...b); ctx.rotate(Math.PI / 4); ctx.fillStyle = '#e8eef7';
      ctx.fillRect(-5 * grow, -5 * grow, 10 * grow, 10 * grow); ctx.restore();
    }

    // repartidores
    state.deliverers.forEach((d, i) => {
      const p = P(where[i]);
      ctx.shadowColor = d.color; ctx.shadowBlur = 18; ctx.fillStyle = d.color; dot(p, 13); ctx.fill(); ctx.shadowBlur = 0;
      ctx.fillStyle = '#08111f'; ctx.font = '600 10px "IBM Plex Mono"'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('R' + d.id, p[0], p[1] + .5);
      if (d.orders) {
        ctx.fillStyle = '#e8eef7'; dot([p[0] + 11, p[1] - 11], 7); ctx.fill();
        ctx.fillStyle = '#08111f'; ctx.fillText(d.orders, p[0] + 11, p[1] - 10.5);
      }
    });

    // entregas y choques
    effects = effects.filter(e => now - e.at < e.life);
    for (const e of effects) {
      const t = Math.max(0, (now - e.at) / e.life), p = P(e.pos);
      ctx.globalAlpha = 1 - t; ctx.strokeStyle = ctx.fillStyle = e.color; ctx.lineWidth = 3 * (1 - t) + 1;
      if (e.type === 'done') {
        for (let i = 0; i < 12; i++) {
          const a = i * Math.PI / 6, r = 14 + 34 * t;
          dot([p[0] + Math.cos(a) * r, p[1] + Math.sin(a) * r], 3 * (1 - t)); ctx.fill();
        }
        ctx.font = '700 15px "Bricolage Grotesque"'; ctx.textAlign = 'center'; ctx.fillText('+1', p[0], p[1] - 22 - 26 * t);
      } else {
        for (const lag of [0, .18, .36]) if (t > lag) { dot(p, (t - lag) * 90); ctx.stroke(); }
        ctx.font = '600 20px "IBM Plex Sans"'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('✕', ...p);
      }
      ctx.globalAlpha = 1;
    }
  }

  function update(next) {
    const now = performance.now(), restarted = !state || next.step <= state.step && next.step === 0;
    if (restarted) { effects = []; born.clear(); lastEvent = ''; }
    const moved = restarted || next.step !== state.step;
    if (restarted) prev = null;
    else if (moved) prev = state;
    if (prev && moved) tween = Math.max(120, Math.min(now - stateAt, stepSeconds() * 1000));
    if (moved) stateAt = now;
    state = next;

    next.orders.forEach(o => born.has(o.id) || born.set(o.id, now));
    if (moved && prev) {
      next.deliverers.forEach(d => {
        const old = prev.deliverers[d.id];
        if (old && d.done > old.done) effects.push({ type: 'done', pos: d.pos, color: d.color, at: now + tween * .8, life: 900 });
      });
    }

    // choques nuevos, tomados del registro de eventos
    const ids = next.events.map(e => `${e.t}|${e.msg}`);
    const seen = ids.indexOf(lastEvent);
    const fresh = lastEvent ? next.events.slice(seen + 1) : [];
    fresh.forEach(e => {
      const m = e.type === 'ACCIDENTE' && e.msg.match(/\((\d+), (\d+)\)/);
      if (!m) return;
      const xy = n => [n % next.grid_size, Math.floor(n / next.grid_size)];
      const [a, b] = [xy(+m[1]), xy(+m[2])];
      effects.push({ type: 'crash', pos: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], color: '#ff6f61', at: now, life: 1600 });
    });

    const changed = ids.at(-1) !== lastEvent;
    lastEvent = ids.at(-1) || '';
    return { changed, fresh: fresh.length };
  }

  requestAnimationFrame(draw);
  return view;
}
