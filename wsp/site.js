'use strict';

async function csv(name) {
  const response = await fetch('data/' + name, {credentials: 'same-origin'});
  if (!response.ok) throw new Error('evidence not available');
  const text = (await response.text()).trim();
  const lines = text.split(/\r?\n/);
  const fields = lines.shift().split(',');
  return lines.map(line => {
    const values = line.split(',');
    if (values.length !== fields.length) throw new Error('unexpected evidence format');
    return Object.fromEntries(fields.map((key, i) => [key, values[i]]));
  });
}

function pct(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0 || n > 1) throw new Error('invalid rate');
  return (100 * n).toFixed(1) + '%';
}

async function renderTasks() {
  const tbody = document.querySelector('#task-rows');
  const filter = document.querySelector('#task-filter');
  const info = document.querySelector('#task-result');
  try {
    const rows = await csv('task-summary.csv');
    if (rows.length !== 50) throw new Error('unexpected task count');
    const number = key => rows.reduce((s, row) => s + Number(row[key]), 0);
    if (number('valid_episodes') !== 302 || number('successes') !== 259 ||
        number('policy_failures') !== 43) throw new Error('scope total differs');
    function update() {
      const needle = filter.value.trim().toLowerCase();
      const selected = rows.filter(row => row.task.toLowerCase().includes(needle));
      tbody.replaceChildren(...selected.map(row => {
        const tr = document.createElement('tr');
        const cells = [row.task, row.valid_episodes, row.successes, row.policy_failures,
          pct(row.success_rate), pct(row.wilson_95_low) + ' – ' + pct(row.wilson_95_high)];
        for (const [i, value] of cells.entries()) {
          const td = document.createElement('td');
          const markup = i === 0 ? document.createElement('code') : td;
          markup.textContent = value;
          if (i === 0) td.append(markup);
          tr.append(td);
        }
        return tr;
      }));
      info.textContent = '显示 ' + selected.length + ' / ' + rows.length + ' 项任务';
    }
    filter.addEventListener('input', update);
    update();
  } catch {
    tbody.firstElementChild.firstElementChild.textContent = '页面未能读取表格；可直接下载上方 CSV。';
  }
}

const SVG = 'http://www.w3.org/2000/svg';
const svgElement = (type, fields = {}, text = null) => {
  const node = document.createElementNS(SVG, type);
  for (const [key, value] of Object.entries(fields)) node.setAttribute(key, value);
  if (text !== null) node.textContent = text;
  return node;
};

function enableGallery() {
  const controls = document.querySelector('#gallery-controls');
  const cards = Array.from(document.querySelectorAll('#gallery .video-card'));
  if (!controls || !cards.length) return;
  const buttons = Array.from(controls.querySelectorAll('button[data-result]'));
  const task = controls.querySelector('#gallery-task');
  const count = controls.querySelector('#gallery-count');
  let result = 'all';
  const update = () => {
    const shownTasks = new Set();
    let shown = 0;
    for (const card of cards) {
      const match = (result === 'all' || card.dataset.outcome === result) &&
        (task.value === 'all' || task.value === card.dataset.task);
      card.hidden = !match;
      if (match) {
        shown++;
        shownTasks.add(card.dataset.task);
      } else {
        card.querySelector('video').pause();
        card.querySelector('details').open = false;
      }
    }
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.result === result));
    count.textContent = shown === 0 ? '没有符合筛选条件的录像' :
      '显示 ' + shown + ' / ' + cards.length + ' 段 · ' + shownTasks.size + ' 项任务';
  };
  for (const button of buttons) button.addEventListener('click', () => {
    result = button.dataset.result;
    update();
  });
  task.addEventListener('change', update);
  for (const card of cards) {
    const player = card.querySelector('video');
    card.querySelector('details').addEventListener('toggle', event => {
      if (!event.currentTarget.open) player.pause();
    });
    player.addEventListener('play', () => {
      for (const other of cards) if (other !== card) other.querySelector('video').pause();
    });
  }
  window.addEventListener('hashchange', () => {
    const card = cards.find(item => '#' + item.id === location.hash);
    if (card && card.hidden) {
      task.value = 'all';
      result = 'all';
      update();
      card.scrollIntoView();
    }
  });
  controls.hidden = false;
  update();
}

async function renderHammer() {
  const root = document.querySelector('#hammer-chart');
  try {
    const rows = await csv('hammer-window-90-105.csv');
    const series = [
      {seed: '3200004', color: '#00635d', ok: 'true', label: '成功局'},
      {seed: '3200007', color: '#a64620', ok: 'false', label: '失败局'}
    ].map(spec => ({
      ...spec,
      points: rows.filter(r => r.actual_seed === spec.seed && r.official_success === spec.ok)
        .map(r => [Number(r.action), Number(r.measured_xy_margin_mm)]).sort((a,b) => a[0]-b[0])
    }));
    if (series.some(s => s.points.length !== 16 || s.points.some((v, i) =>
      v[0] !== i+90 || !Number.isFinite(v[1])))) throw new Error('invalid trajectory subset');
    const values = series.flatMap(s => s.points.map(p => p[1]));
    const min = Math.min(0, ...values);
    const max = Math.max(0, ...values);
    const step = max-min <= 42 ? 10 : 20;
    const low = Math.floor(min/step)*step;
    const high = Math.ceil(max/step)*step;
    const redraw = () => {
      const w = Math.max(320, Math.min(1060, root.clientWidth));
      const h = 270;
      const left = 48, right = w-18, top = 16, bottom = h-47;
      const sx = v => left+(v-90)/15*(right-left);
      const sy = v => bottom-(v-low)/(high-low)*(bottom-top);
      const svg = svgElement('svg',{viewBox: '0 0 '+w+' '+h,role:'img','aria-labelledby':'hammer-title hammer-desc'});
      svg.append(svgElement('title',{id:'hammer-title'},'锤击两案例：动作 90 至 105 的水平边界余量'));
      svg.append(svgElement('desc',{id:'hammer-desc'},'负值表示锤尖满足 X 和 Y 的位置门槛。成功例有满足的动作，失败例没有。该图不含官评接触判据。'));
      svg.append(svgElement('rect',{x:left,y:sy(0),width:right-left,height:bottom-sy(0),class:'chart-pass'}));
      for (let i=low;i<=high;i+=step) {
        svg.append(svgElement('line',{x1:left,y1:sy(i),x2:right,y2:sy(i),class:i===0?'chart-threshold':'chart-axis'}));
        svg.append(svgElement('text',{x:left-9,y:sy(i)+5,'text-anchor':'end',class:'chart-label'},String(i)));
      }
      for (const i of w<540 ? [90,95,100,105] : [90,93,96,99,102,105]) {
        svg.append(svgElement('text',{x:sx(i),y:bottom+22,'text-anchor':'middle',class:'chart-label'},String(i)));
      }
      svg.append(svgElement('text',{x:left,y:top-3,class:'chart-label'},'边界余量 (mm)'));
      svg.append(svgElement('text',{x:(left+right)/2,y:h-3,'text-anchor':'middle',class:'chart-label'},'执行动作索引'));
      for (const s of series) {
        const points = s.points.map(p => sx(p[0]).toFixed(2)+','+sy(p[1]).toFixed(2)).join(' ');
        svg.append(svgElement('polyline',{points,fill:'none',stroke:s.color,'stroke-width':2.65,
          'stroke-linejoin':'round','stroke-linecap':'round'}));
        for (const p of s.points) {
          const dot = svgElement('circle',{cx:sx(p[0]),cy:sy(p[1]),r:2.7,fill:s.color});
          dot.append(svgElement('title',{},s.label+' · 动作 '+p[0]+' · '+p[1].toFixed(2)+' mm'));
          svg.append(dot);
        }
      }
      root.replaceChildren(svg);
    };
    redraw();
    if (typeof ResizeObserver==='function') {
      let width = root.clientWidth;
      const observer = new ResizeObserver(() => {
        if (root.clientWidth !== width) {
          width = root.clientWidth;
          redraw();
        }
      });
      observer.observe(root);
    }
  } catch {
    root.textContent = '页面未能读取轨迹；可用下面的 CSV 复算。';
  }
}

renderTasks();
renderHammer();
enableGallery();
