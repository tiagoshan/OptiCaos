'use strict';
const $ = id => document.getElementById(id);
const stepSeconds = () => +$('speed').value;
const pad = { x: 50, y: 90, shift: 14 };
const views = {
  aco: createMapView($('map-aco'), { stepSeconds, pad }),
  nearest: createMapView($('map-nearest'), { stepSeconds, pad }),
};

// [etiqueta, lectura, gana el mayor, formato]
const ROWS = [
  ['Entregados', m => m.delivered, true, v => v],
  ['A tiempo', m => m.delivered ? m.on_time : null, true, v => v + ' %'],
  ['Tiempo medio', m => m.delivered ? m.avg_time : null, false, v => v.toFixed(1)],
  ['Sin entregar', m => m.pending + m.active, false, v => v],
];

Chart.defaults.color = '#8496b0';
Chart.defaults.font.family = 'IBM Plex Sans';
Chart.defaults.font.size = 10;
const axis = { grid: { color: 'rgba(34,51,77,.6)' }, border: { display: false } };
const line = (label, color, dash) => ({ label, data: [], borderColor: color, borderDash: dash, borderWidth: 2, pointRadius: 0 });
const chart = new Chart($('c-duel'), {
  type: 'line',
  data: { labels: [], datasets: [line('ACO', '#3ee6c4', []), line('Vecino', '#f2b84b', [5, 4])] },
  options: { responsive: true, maintainAspectRatio: false, animation: false, scales: { x: { ...axis, ticks: { maxTicksLimit: 8 } }, y: axis },
    interaction: { mode: 'index', intersect: false }, plugins: { legend: { labels: { boxWidth: 12, boxHeight: 2 } } } },
});

function receive({ aco, nearest }) {
  views.aco.update(aco);
  views.nearest.update(nearest);
  const { labels, datasets } = chart.data;
  if (aco.step === 0) { labels.length = 0; datasets.forEach(d => d.data.length = 0); }
  if (aco.step !== labels.at(-1) && aco.step > 0) {
    labels.push(aco.step);
    [aco, nearest].forEach((s, i) => datasets[i].data.push(s.metrics.delivered ? s.metrics.avg_time : null));
  }
  chart.update();

  $('stepn').textContent = aco.step;
  $('score').innerHTML = ROWS.map(([name, read, higher, show]) => {
    const values = [read(aco.metrics), read(nearest.metrics)];
    const cells = values.map((v, i) => {
      const other = values[1 - i];
      const wins = v !== null && other !== null && v !== other && (v > other) === higher;
      return `<td class="${wins ? 'win' : ''}">${v === null ? '–' : show(v)}</td>`;
    });
    return `<tr><th>${name}</th>${cells.join('')}</tr>`;
  }).join('');

  $('run').textContent = aco.running ? '❚❚ Pausar' : '▶ Iniciar';
  $('run').classList.toggle('run', aco.running);
}

let ws;
const send = o => ws.readyState === 1 && ws.send(JSON.stringify(o));
const params = () => ({ lambda: +$('lambda').value, capacity: +$('capacity').value,
  n_deliverers: +$('deliv').value, seed: +$('seed').value });
function reset() {
  Object.values(views).forEach(v => v.clear());
  send({ cmd: 'reset', params: params() });
}

function connect() {
  ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/compare`);
  const badge = on => $('conn').classList.toggle('on', on);
  ws.onopen = () => { badge(true); send({ cmd: 'speed', value: stepSeconds() }); reset(); };
  ws.onmessage = e => receive(JSON.parse(e.data));
  ws.onclose = () => { badge(false); setTimeout(connect, 2000); };
}

$('run').onclick = () => send({ cmd: 'toggle' });
$('step').onclick = () => send({ cmd: 'step' });
$('crash').onclick = () => send({ cmd: 'accident' });
$('reset').onclick = reset;
document.querySelectorAll('input[type=range]').forEach(i => i.oninput = () => {
  i.parentNode.querySelector('output').textContent = i.value;
  if (i.id === 'speed') send({ cmd: 'speed', value: +i.value });
});

connect();
