import {renderGraph, kindLabels, categoryLabels, kindColors, categoryColors} from './graph.js';

const $ = id => document.getElementById(id);
const screen = window.matchMedia('(max-width: 840px)');
const viewport = $('viewport');
const sheet = $('sheet');
const inspector = $('inspector');
const details = $('inspector-body');
const models = new Map();
const loaded = new Map();
let model, mod, selected, graph, version = 0, scale = 1, fitMode = 'initial';
let searchMatches = [], matchIndex = -1;

function el(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text != null) element.textContent = text;
  return element;
}
function icon(id) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const use = document.createElementNS(ns, 'use');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('class', 'icon');
  use.setAttribute('href', '#' + id);
  svg.append(use);
  return svg;
}
function button(className, label, action) {
  const node = el('button', className, label);
  node.type = 'button';
  node.addEventListener('click', action);
  return node;
}
function section(title, ...children) {
  const node = el('section', 'detail-section');
  node.append(el('h4', '', title), ...children);
  return node;
}
function withSwatch(label, tone, square = false) {
  const line = el('span', 'key-label');
  const key = el('i', 'swatch' + (square ? ' square' : ''));
  if (tone) {
    key.style.setProperty('--fill', tone.fill);
    key.style.setProperty('--stroke', tone.stroke);
  }
  key.setAttribute('aria-hidden', 'true');
  line.append(key, document.createTextNode(label));
  return line;
}
const isOperator = node => ['op','operator'].includes(node.kind);
function nodeTone(node) {
  return isOperator(node) ? categoryColors[node.categories?.[0]] : kindColors[node.kind];
}
function nodeShape(node) {
  return Array.isArray(node.shape) ? '[' + node.shape.join(', ') + ']' : (node.shape || '');
}
function readRoute() {
  const q = new URLSearchParams(location.search);
  return {modelId:q.get('model'), moduleId:q.get('module'), nodeId:q.get('node')};
}
function urlFor(modelId, moduleId, nodeId) {
  const url = new URL(location.href);
  for (const [key, value] of Object.entries({model:modelId, module:moduleId, node:nodeId})) {
    if (value) url.searchParams.set(key, value);
    else url.searchParams.delete(key);
  }
  return url;
}
function navigate(modelId, moduleId, nodeId = null, locate = false) {
  const url = urlFor(modelId, moduleId, nodeId);
  if (url.href !== location.href) {
    let trail = [];
    if (modelId === model?.id && mod && moduleId) {
      const current = modulePath().map(m => m.id);
      if (current.includes(moduleId)) trail = current.slice(0,current.indexOf(moduleId)+1);
      else if (mod.nodes.some(n => n.target === moduleId)) trail = [...current,moduleId];
    }
    history.pushState({trail}, '', url);
  }
  showRoute(locate);
}
async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error('HTTP ' + response.status);
  return response.json();
}
function status(text, retry) {
  const node = $('status');
  node.replaceChildren();
  node.hidden = !text;
  if (!text) return;
  node.append(el('span', '', text));
  if (retry) node.append(button('text-button', '重试', retry));
}
async function init() {
  try {
    const data = await json('/api/models');
    for (const entry of data.models) models.set(entry.id, entry);
    if (!models.size) { status('暂无可浏览的模型。'); return; }
    $('models').replaceChildren(...[...models.values()].map(m => new Option(m.name, m.id)));
    $('models').disabled = false;
    await showRoute(true);
  } catch {
    status('未能读取模型目录。', init);
  }
}
async function showRoute(locate = false, openOverview = false) {
  const request = ++version;
  const route = readRoute();
  const modelId = models.has(route.modelId) ? route.modelId : models.keys().next().value;
  if (!modelId) return;
  const modelChanged = model?.id !== modelId;
  $('models').value = modelId;
  try {
    if (!loaded.has(modelId)) {
      status('正在读取模型…');
      $('modules').disabled = true;
      loaded.set(modelId, json('/api/models/' + encodeURIComponent(modelId))
        .catch(error => { loaded.delete(modelId); throw error; }));
    }
    const next = await loaded.get(modelId);
    if (request !== version) return;
    const module = next.modules.find(m => m.id === route.moduleId) || next.modules[0];
    if (!module) throw new Error('模型没有可浏览的模块');
    const moduleChanged = modelChanged || mod?.id !== module.id;
    model = next;
    mod = module;
    if (modelChanged) {
      $('modules').replaceChildren(...model.modules.map(m => new Option(m.title, m.id)));
    }
    $('modules').disabled = false;
    $('modules').value = mod.id;
    const node = mod.nodes.find(n => n.id === route.nodeId);
    const canonical = urlFor(model.id, mod.id, node?.id);
    if (canonical.href !== location.href) history.replaceState(history.state, '', canonical);
    selected = node || null;
    closeSearch();
    if (moduleChanged) renderModule();
    graph.select(selected?.id || null);
    showPanel(openOverview);
    status('');
    if (selected && locate) locateNode(selected.id);
    else if (selected && screen.matches) keepSelectedVisible(selected.id);
  } catch {
    if (request !== version) return;
    if (modelChanged) {
      graph = mod = model = selected = null;
      sheet.replaceChildren();
      details.replaceChildren();
      $('module-title').textContent = models.get(modelId).name;
      $('module-summary').textContent = '';
      $('breadcrumbs').replaceChildren();
      $('view-row').hidden = true;
      $('modules').replaceChildren();
      $('modules').disabled = true;
      inspector.classList.remove('is-open');
    }
    status('未能加载计算图。', () => showRoute(true));
  }
}

// A module can be entered through more than one layer. Use the shortest path
// from the model overview when restoring a shared URL.
function modulePath() {
  const root = model.modules[0];
  const byId = new Map(model.modules.map(m => [m.id, m]));
  const trail = history.state?.trail;
  if (Array.isArray(trail) && trail[0] === root.id && trail[trail.length-1] === mod.id) {
    const actual = trail.map(id => byId.get(id));
    if (actual.every((m,i) => m && (!i || actual[i-1].nodes.some(n => n.target === m.id)))) return actual;
  }
  const paths = [[root]];
  const seen = new Set([root.id]);
  for (const path of paths) {
    const last = path[path.length - 1];
    if (last.id === mod.id) return path;
    for (const node of last.nodes) {
      if (byId.has(node.target) && !seen.has(node.target)) {
        seen.add(node.target);
        paths.push([...path, byId.get(node.target)]);
      }
    }
  }
  return [root, mod];
}
function renderModule() {
  $('module-title').textContent = mod.title;
  $('module-summary').textContent = mod.summary || '';
  document.title = mod.title + ' · ' + model.name + ' · 模型结构浏览器';
  const nav = $('breadcrumbs');
  nav.replaceChildren(el('span', 'crumb-model', model.name));
  for (const item of modulePath()) {
    const here = mod.id === item.id;
    const crumb = here ? el('span', 'crumb-current', item.title) :
      button('', item.title, () => navigate(model.id, item.id));
    if (here) crumb.setAttribute('aria-current', 'page');
    nav.append(icon('chevron'), crumb);
  }
  $('legend').hidden = true;
  $('legend-toggle').setAttribute('aria-expanded', 'false');
  renderLegend();
  renderViews();
  sheet.replaceChildren();
  graph = renderGraph(sheet, mod, {
    selectedId:selected?.id,
    showShapes:$('shapes').checked,
    onSelect:id => navigate(model.id, mod.id, id),
    onOpenTarget:target => navigate(model.id, target),
  });
  fitMode = 'initial';
  applyFit();
  viewport.scrollTo({top:0, left:Math.max(0,(graph.width * scale - viewport.clientWidth)/2)});
}
function renderViews() {
  const views = (mod.views || []).filter(v => model.modules.some(m => m.id === v.id));
  const row = $('view-row');
  row.hidden = views.length < 2;
  $('views').replaceChildren();
  if (row.hidden) return;
  for (const view of views) {
    const b = button('view-button', view.title, () => {
      if (view.id === mod.id) return;
      const nextModule = model.modules.find(m => m.id === view.id);
      const shared = selected && nextModule.nodes.find(n =>
        n.id === selected.id && n.kind === selected.kind && n.label === selected.label);
      navigate(model.id, view.id, shared?.id, Boolean(shared));
    });
    b.setAttribute('aria-pressed',String(view.id === mod.id));
    $('views').append(b);
  }
}
function renderLegend() {
  const legend = $('legend');
  legend.replaceChildren();
  function row(title, values, labels, palette, square) {
    if (!values.size) return;
    const group = el('div', 'legend-group');
    group.append(el('strong', '', title));
    const keys = el('div', 'legend-keys');
    for (const key of values) keys.append(withSwatch(labels[key] || key, palette[key], square));
    group.append(keys);
    legend.append(group);
  }
  row('张量类别', new Set(mod.nodes.filter(n => !isOperator(n)).map(n => n.kind)), kindLabels, kindColors, false);
  row('算子类别', new Set(mod.nodes.filter(isOperator).flatMap(n => n.categories || [])), categoryLabels, categoryColors, true);
}
function selectNode(id, locate = true) { navigate(model.id, mod.id, id, locate); }
function showPanel(forceMobile = false) {
  const open = Boolean(selected || forceMobile);
  inspector.classList.toggle('is-open', open);
  $('close').hidden = !open;
  $('inspector-label').textContent = selected ? (isOperator(selected) ? '算子详情' : '张量详情') : '模块概览';
  $('panel-status').textContent = selected ? $('inspector-label').textContent + '，' + (selected.title || selected.label) : mod.title;
  details.replaceChildren();
  if (selected) nodeDetails(selected);
  else moduleDetails();
  details.scrollTop = 0;
}
function moduleDetails() {
  details.append(el('h3', 'panel-title', mod.title));
  if (model.description) details.append(el('p', 'model-description', model.description));
  const operatorCount = mod.nodes.filter(isOperator).length;
  const stats = el('div', 'stats');
  for (const [n, label] of [[operatorCount,'算子'],[mod.nodes.length-operatorCount,'张量'],[mod.edges.length,'依赖边']]) {
    const stat = el('div', '');
    stat.append(el('strong','',n),el('span','',label));
    stats.append(stat);
  }
  details.append(stats);
  const targets = model.modules.filter(m => mod.nodes.some(n => n.target === m.id));
  if (targets.length) {
    const list = el('div', 'target-list');
    for (const target of targets) {
      const b = button('target-row', null, () => navigate(model.id, target.id));
      b.append(icon('diagram'), el('span','',target.title), icon('chevron'));
      list.append(b);
    }
    details.append(section('进入子模块', list));
  }
  const stages = new Map();
  for (const node of mod.nodes) if (node.stage && !stages.has(node.stage)) stages.set(node.stage, node.id);
  if (stages.size) {
    const list = el('div','stage-list');
    for (const [stage, id] of stages) {
      const b = button('stage-row', null, () => locateNode(id));
      b.append(el('i','stage-marker'), el('span','',stage), icon('locate'));
      list.append(b);
    }
    details.append(section('图中阶段', list));
  }
  if (model.sources?.length) {
    const sources = el('div', 'source-list');
    for (const source of model.sources) {
      let url;
      try { url = new URL(source.url); } catch { continue; }
      if (!['https:', 'http:'].includes(url.protocol)) continue;
      const a = el('a', 'source');
      a.href = url.href;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.append(el('span','',source.label), icon('up-right'));
      sources.append(a);
    }
    if (sources.children.length) details.append(section('模型资料', sources));
  }
}
function nodeDetails(node) {
  const operator = isOperator(node);
  const tags = el('div', 'tags');
  if (operator && node.categories?.length) {
    for (const key of node.categories) tags.append(withSwatch(categoryLabels[key] || key, categoryColors[key], true));
  } else tags.append(withSwatch(kindLabels[node.kind] || node.kind, nodeTone(node), operator));
  if (node.stage) tags.append(el('span','stage-name',node.stage));
  details.append(tags);
  const title = el('div', 'detail-title');
  const locate = button('icon-button', null, () => locateNode(node.id));
  locate.append(icon('locate'));
  locate.title = '在图中定位';
  locate.setAttribute('aria-label', '在图中定位 ' + node.label);
  title.append(el('h3', 'panel-title', node.title || node.label), locate);
  details.append(title);
  if (node.detail) details.append(el('p', 'definition', node.detail));
  if (node.target && model.modules.some(m => m.id === node.target)) {
    const target = model.modules.find(m => m.id === node.target);
    const enter = button('enter', null, () => navigate(model.id, target.id));
    enter.append(icon('diagram'), el('span','','进入 ' + target.title), icon('arrow'));
    details.append(enter);
  }
  const shape = nodeShape(node);
  if (shape) details.append(section('张量形状', el('code', 'shape-box', node.label + '　' + shape)));
  if (node.formula) {
    const formula = el('div','formula');
    // The backend emits trusted MathML from the model definitions.
    formula.innerHTML = node.formula;
    details.append(section('计算公式', formula));
  }
  const inputs = mod.edges.filter(e => e[1] === node.id).map(e => e[0]);
  const outputs = mod.edges.filter(e => e[0] === node.id).map(e => e[1]);
  relations(operator ? '输入' : '来源', inputs,
    node.kind === 'weight' ? '模型参数' : node.kind === 'constant' ? '给定系数' : '来自模块外部');
  relations(operator ? '输出' : '消费者', outputs, '传至模块外部');
}
function relations(title, ids, fallback) {
  if (!ids.length) { details.append(section(title, el('p','boundary',fallback))); return; }
  const list = el('div','relations');
  for (const id of new Set(ids)) {
    const n = mod.nodes.find(node => node.id === id);
    if (!n) continue;
    const b = button('relation',null, () => selectNode(id));
    b.title = n.title || n.label;
    const shape = nodeShape(n);
    b.append(withSwatch(n.label, nodeTone(n), isOperator(n)));
    if (shape) b.append(el('code','rel-shape',shape));
    b.append(icon('chevron'));
    list.append(b);
  }
  details.append(section(title,list));
}

function fitScale() {
  const natural = Math.max(60,viewport.clientWidth - 30) / graph.width;
  return fitMode === 'width' ? Math.min(1, natural) : Math.min(1, Math.max(screen.matches ? .76 : .64, natural));
}
function applyFit() { if (graph && fitMode) setScale(fitScale(), false); }
function setScale(value, keepCenter) {
  if (!graph) return;
  const oldScale = scale;
  const cx = (viewport.scrollLeft + viewport.clientWidth / 2 - sheet.offsetLeft) / oldScale;
  const cy = (viewport.scrollTop + viewport.clientHeight / 2 - sheet.offsetTop) / oldScale;
  scale = Math.max(.08, Math.min(4, value));
  const width = graph.width * scale, height = graph.height * scale;
  Object.assign(sheet.style, {width:width+'px', height:height+'px'});
  Object.assign(graph.svg.style, {width:width+'px',height:height+'px'});
  $('zoom-level').textContent = Math.round(scale * 100) + '%';
  $('minus').disabled = scale <= .081;
  $('plus').disabled = scale >= 3.999;
  if (keepCenter) viewport.scrollTo({left:sheet.offsetLeft+cx*scale-viewport.clientWidth/2,top:sheet.offsetTop+cy*scale-viewport.clientHeight/2});
}
function keepSelectedVisible(id) {
  const node = graph.svg.querySelector('[data-node-id="' + CSS.escape(id) + '"]');
  if (!node) return;
  const box = node.getBoundingClientRect(), panel = inspector.getBoundingClientRect();
  if (box.right > panel.left && box.left < panel.right && box.bottom > panel.top - 8) locateNode(id);
}
function locateNode(id) {
  if (!graph) return;
  const pos = graph.locate(id);
  if (!pos) return;
  const panelTop = inspector.getBoundingClientRect().top - viewport.getBoundingClientRect().top;
  const visibleHeight = screen.matches && inspector.classList.contains('is-open') ?
    Math.max(60, Math.min(viewport.clientHeight,panelTop)) : viewport.clientHeight;
  viewport.scrollTo({left:sheet.offsetLeft + pos.x*scale - viewport.clientWidth/2,
    top:sheet.offsetTop + pos.y*scale - visibleHeight*.42});
}
function closePanel() {
  const id = selected?.id;
  if (id) navigate(model.id, mod.id);
  else showPanel(false);
  if (id) graph?.svg.querySelector('[data-node-id="' + CSS.escape(id) + '"]')?.focus({preventScroll:true});
  else if (screen.matches) $('overview-toggle').focus();
}

function closeSearch() {
  matchIndex = -1;
  searchMatches = [];
  $('search-results').hidden = true;
  $('search').setAttribute('aria-expanded', 'false');
  $('search').removeAttribute('aria-activedescendant');
}
function search() {
  const q = $('search').value.trim().toLowerCase();
  if (!model || !q) { closeSearch(); return; }
  const modules = [mod, ...model.modules.filter(m => m.id !== mod.id)];
  searchMatches = [];
  for (const m of modules) {
    for (const n of m.nodes) {
      if ((n.label + ' ' + (n.title || '') + ' ' + n.id).toLowerCase().includes(q)) searchMatches.push([m,n]);
    }
  }
  searchMatches = searchMatches.slice(0,24);
  const list = $('search-results');
  list.replaceChildren();
  matchIndex = -1;
  $('search').removeAttribute('aria-activedescendant');
  if (!searchMatches.length) list.append(el('p','no-results','没有找到相关节点'));
  searchMatches.forEach(([m,n],i) => {
    const b = el('div','search-hit');
    b.id = 'match-' + i;
    b.setAttribute('role','option');
    b.setAttribute('aria-selected','false');
    b.append(withSwatch(n.label, nodeTone(n), isOperator(n)), el('small','',m.title));
    b.title = n.title || n.label;
    b.addEventListener('mousedown', event => event.preventDefault());
    b.addEventListener('click', () => activateMatch(i));
    list.append(b);
  });
  list.hidden = false;
  $('search').setAttribute('aria-expanded','true');
}
function activateMatch(i) {
  const result = searchMatches[i];
  if (!result) return;
  $('search').value = '';
  $('search').blur();
  navigate(model.id, result[0].id, result[1].id, true);
}
$('search').addEventListener('input', search);
$('search').addEventListener('focus', search);
$('search').addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    event.stopPropagation();
    closeSearch();
    $('search').blur();
  } else if (['ArrowDown','ArrowUp','Enter'].includes(event.key) && searchMatches.length) {
    event.preventDefault();
    if (event.key === 'Enter') { activateMatch(Math.max(0,matchIndex)); return; }
    matchIndex = event.key === 'ArrowDown' ? (matchIndex+1)%searchMatches.length :
      (matchIndex<0 ? searchMatches.length-1 : (matchIndex-1+searchMatches.length)%searchMatches.length);
    [...$('search-results').children].forEach((n,i) => n.setAttribute('aria-selected',String(i===matchIndex)));
    const current = $('match-'+matchIndex);
    $('search').setAttribute('aria-activedescendant', current.id);
    current.scrollIntoView({block:'nearest'});
  }
});
$('search-wrap').addEventListener('focusout', event => {
  if (!$('search-wrap').contains(event.relatedTarget)) closeSearch();
});
const toggleLegend = open => {
  $('legend').hidden = !open;
  $('legend-toggle').setAttribute('aria-expanded', String(open));
};
$('legend-toggle').addEventListener('click', () => toggleLegend($('legend').hidden));
document.addEventListener('click', e => {
  if (!$('search-wrap').contains(e.target)) closeSearch();
  if (!e.target.closest('.legend-wrap')) toggleLegend(false);
});
document.addEventListener('keydown', e => {
  if (e.key === '/' && !e.ctrlKey && !e.metaKey && !['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)) {
    e.preventDefault();
    $('search').focus();
  }
  if (e.key === 'Escape') {
    if (!$('legend').hidden) { toggleLegend(false); $('legend-toggle').focus(); }
    else if (mod && (selected || inspector.classList.contains('is-open'))) closePanel();
  }
});
$('models').addEventListener('change', e => { $('search').value=''; navigate(e.target.value); });
$('modules').addEventListener('change', e => navigate(model.id,e.target.value));
$('close').addEventListener('click', closePanel);
$('overview-toggle').addEventListener('click', () => {
  if (!mod) return;
  if (selected) {
    history.pushState(history.state, '', urlFor(model.id, mod.id));
    showRoute(false, true);
  } else showPanel(true);
});
$('shapes').addEventListener('change', () => graph?.setShapes($('shapes').checked));
for (const [id,factor] of [['minus',1/1.18],['plus',1.18]]) $(id).addEventListener('click', () => {
  fitMode = ''; setScale(scale*factor,true);
});
$('fit').addEventListener('click', () => { fitMode = 'width'; applyFit(); });
new ResizeObserver(applyFit).observe(viewport);
new ResizeObserver(() => inspector.parentElement.style.setProperty('--panel-height', inspector.offsetHeight+'px')).observe(inspector);
window.addEventListener('popstate', () => showRoute(true));
init();
