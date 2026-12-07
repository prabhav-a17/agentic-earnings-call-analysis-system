/* Earnings Call Review Copilot front end. Plain JavaScript, no build step, no network beyond this app. */
(function () {
  'use strict';

  var VERDICT_LABEL = { answered: 'Answered', partial: 'Partial', deflected: 'Deflected' };
  var TYPE_LABEL = {
    policy_refusal: 'Policy refusal', deferral: 'Deferral', pivot: 'Pivot', generic: 'Generic',
    non_numeric: 'No number given', different_question: 'Answered a different question'
  };
  var TOPIC_LABEL = {
    data_center_demand: 'Data center demand', supply_capacity: 'Supply and capacity', gross_margin: 'Gross margin',
    china_export: 'China and export controls', networking: 'Networking', gaming_pc: 'Gaming and PC',
    auto_robotics: 'Automotive and robotics', sovereign_ai: 'Sovereign AI',
    competition_custom: 'Competition and custom chips', product_roadmap: 'Product roadmap',
    inference_software: 'Inference and software', capital_return_spending: 'Capital return and spending',
    other: 'Other'
  };
  var FLAG_LABEL = { none: 'Typical', notable: 'Notable change', unusual: 'Unusual', insufficient_history: 'Not enough history' };
  var MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

  var index = [];
  var current = null;
  var modelReady = false;
  var filters = { verdict: 'all', exec: '', topic: '' };

  function $(selector, root) { return (root || document).querySelector(selector); }
  function $all(selector, root) { return Array.prototype.slice.call((root || document).querySelectorAll(selector)); }

  /* Build DOM safely: text is always set with textContent. */
  function el(tag, attrs) {
    var node = document.createElement(tag);
    attrs = attrs || {};
    Object.keys(attrs).forEach(function (key) {
      var value = attrs[key];
      if (value == null || value === false) return;
      if (key === 'text') node.textContent = value;
      else if (key === 'class') node.className = value;
      else if (key.slice(0, 2) === 'on') node.addEventListener(key.slice(2).toLowerCase(), value);
      else node.setAttribute(key, value === true ? '' : value);
    });
    for (var i = 2; i < arguments.length; i++) {
      var child = arguments[i];
      if (child == null || child === false) continue;
      if (Array.isArray(child)) child.forEach(function (c) { if (c) node.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); });
      else node.appendChild(typeof child === 'string' ? document.createTextNode(child) : child);
    }
    return node;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); return node; }

  function api(path, options) {
    return fetch(path, options).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (body) {
        if (!response.ok) throw new Error(body.detail || response.statusText || 'Request failed');
        return body;
      });
    });
  }

  function quarterLabel(fq) {
    var match = /^FY(\d{4})Q(\d)$/.exec(fq || '');
    return match ? 'Q' + match[2] + ' FY' + match[1] : (fq || '');
  }
  function dateLabel(iso) {
    if (!iso) return '';
    var parts = iso.slice(0, 10).split('-').map(Number);
    return MONTHS[parts[1] - 1] + ' ' + parts[2] + ', ' + parts[0];
  }
  function pct(x, digits) { return x == null ? '–' : (x * 100).toFixed(digits == null ? 0 : digits) + '%'; }
  function signedPct(x) { return x == null ? '–' : (x >= 0 ? '+' : '−') + Math.abs(x * 100).toFixed(2) + '%'; }
  function metricValue(metric, value) {
    if (value == null) return '–';
    if (metric === 'deflection_rate') return pct(value);
    if (metric === 'answer_words') return Math.round(value) + ' words';
    return Number(value).toFixed(1);
  }
  function words(n) { return n === 1 ? '1 word' : n + ' words'; }
  function withUnit(metric, value) {
    var text = metricValue(metric, value);
    return /_per_100$/.test(metric) && value != null ? text + ' per 100 words' : text;
  }

  function show(screen) {
    ['input', 'progress', 'report'].forEach(function (name) { $('#' + name + '-screen').hidden = name !== screen; });
    $('#new-review').hidden = screen === 'input';
    window.scrollTo(0, 0);
  }

  /* ---------- Model status ---------- */
  function loadStatus() {
    return api('/api/review/status').then(function (status) {
      var pill = $('#model-status');
      var o = status.ollama || {};
      modelReady = !!(o.running && o.model_available);
      if (modelReady) { pill.textContent = status.model + ' ready (local)'; pill.className = 'pill pill-ok'; }
      else if (o.running) { pill.textContent = 'Model not pulled yet'; pill.className = 'pill pill-warn'; }
      else { pill.textContent = 'Local model offline'; pill.className = 'pill pill-warn'; }
      pill.title = modelReady ? 'New uploads are judged by the local open-source model.'
        : 'New uploads will be judged by the keyword rules until Ollama is running with ' + status.model + '. Saved reviews are unaffected.';
      $('#up-model').checked = modelReady;
    }).catch(function () { $('#model-status').textContent = 'Status unavailable'; });
  }

  /* ---------- Input screen ---------- */
  function loadIndex() {
    return api('/api/review/calls').then(function (data) {
      index = data.calls || [];
      var companies = [];
      index.filter(function (c) { return c.origin === 'library'; }).forEach(function (c) {
        if (companies.indexOf(c.company) < 0) companies.push(c.company);
      });
      var companySelect = clear($('#company-select'));
      companies.forEach(function (name) { companySelect.appendChild(el('option', { value: name, text: name })); });
      fillQuarters();
      $('#library-empty').hidden = companies.length > 0;
      $('#analyze-library').disabled = companies.length === 0;
      renderRecent();
      renderSwitcher();
    });
  }

  function fillQuarters() {
    var company = $('#company-select').value;
    var select = clear($('#quarter-select'));
    index.filter(function (c) { return c.origin === 'library' && c.company === company; })
      .sort(function (a, b) { return a.call_date < b.call_date ? 1 : -1; })
      .forEach(function (c) {
        var label = quarterLabel(c.fiscal_quarter) + ' · call ' + dateLabel(c.call_date) + (c.period_label ? ' (' + c.period_label + ')' : '');
        select.appendChild(el('option', { value: c.call_id, text: label }));
      });
  }

  function renderRecent() {
    var list = clear($('#recent-list'));
    var recent = index.slice().sort(function (a, b) { return (a.generated_at || '') < (b.generated_at || '') ? 1 : -1; }).slice(0, 6);
    if (!recent.length) { list.appendChild(el('li', { class: 'muted', text: 'Nothing yet.' })); return; }
    recent.forEach(function (c) {
      list.appendChild(el('li', null, el('button', { onClick: function () { openCall(c.call_id); } },
        el('span', null, el('b', { text: c.company }), ' ' + quarterLabel(c.fiscal_quarter)),
        el('span', { class: 'recent-meta', text: (c.origin === 'upload' ? 'Uploaded · ' : '') + c.questions + ' questions · ' + dateLabel(c.call_date) }))));
    });
  }

  function renderSwitcher() {
    var select = clear($('#r-switch'));
    index.slice().sort(function (a, b) { return a.call_date < b.call_date ? 1 : -1; }).forEach(function (c) {
      select.appendChild(el('option', { value: c.call_id, text: c.company + ' ' + quarterLabel(c.fiscal_quarter) + (c.origin === 'upload' ? ' (uploaded)' : '') }));
    });
    if (current) select.value = current.call_id;
  }

  function openCall(callId) {
    return api('/api/review/calls/' + encodeURIComponent(callId)).then(function (review) {
      current = review;
      filters = { verdict: 'all', exec: '', topic: '' };
      renderReport();
      show('report');
      if (history.replaceState) history.replaceState(null, '', '#' + callId);
    }).catch(function (error) { alert(error.message); });
  }

  /* ---------- Upload ---------- */
  function setupUpload() {
    var zone = $('#dropzone');
    var input = $('#file-input');
    function pick(file) {
      if (!file) return;
      zone.dataset.ready = '1';
      $('#drop-label').textContent = file.name + ' (' + Math.round(file.size / 1024) + ' KB)';
      zone._file = file;
    }
    input.addEventListener('change', function () { pick(input.files[0]); });
    ['dragenter', 'dragover'].forEach(function (type) {
      zone.addEventListener(type, function (event) { event.preventDefault(); zone.classList.add('drag'); });
    });
    ['dragleave', 'drop'].forEach(function (type) {
      zone.addEventListener(type, function (event) { event.preventDefault(); zone.classList.remove('drag'); });
    });
    zone.addEventListener('drop', function (event) { pick(event.dataTransfer.files[0]); });

    $('#analyze-upload').addEventListener('click', function () {
      var error = $('#upload-error');
      error.hidden = true;
      var file = zone._file;
      var fields = { company: $('#up-company').value.trim(), ticker: $('#up-ticker').value.trim(),
        fiscal_quarter: $('#up-quarter').value.trim(), call_date: $('#up-date').value };
      if (!file) { error.textContent = 'Choose a transcript file first.'; error.hidden = false; return; }
      if (!fields.company || !fields.ticker || !fields.fiscal_quarter || !fields.call_date) {
        error.textContent = 'Fill in company, ticker, fiscal quarter and call date.'; error.hidden = false; return;
      }
      var form = new FormData();
      form.append('file', file);
      Object.keys(fields).forEach(function (key) { form.append(key, fields[key]); });
      form.append('use_model', $('#up-model').checked ? 'true' : 'false');
      $('#analyze-upload').disabled = true;
      api('/api/review/analyze', { method: 'POST', body: form }).then(function (job) {
        $('#progress-name').textContent = fields.company + ' ' + quarterLabel(fields.fiscal_quarter);
        $('#progress-error').hidden = true;
        $('#progress-note').textContent = '';
        $all('#steps li').forEach(function (li) { li.className = ''; });
        show('progress');
        pollJob(job.job_id);
      }).catch(function (err) {
        error.textContent = err.message; error.hidden = false;
      }).then(function () { $('#analyze-upload').disabled = false; });
    });
  }

  function pollJob(jobId) {
    var order = ['parsing', 'pairing', 'scoring', 'comparing', 'building'];
    api('/api/review/jobs/' + jobId).then(function (job) {
      var at = order.indexOf(job.step);
      $all('#steps li').forEach(function (li) {
        var i = order.indexOf(li.dataset.step);
        li.className = job.status === 'done' || (at >= 0 && i < at) ? 'done' : (i === at ? 'active' : '');
      });
      $('#score-count').textContent = job.total ? '(' + job.done + ' of ' + job.total + ')' : '';
      if (job.note) $('#progress-note').textContent = job.note;
      if (job.status === 'error') {
        $('#progress-error').textContent = 'Something went wrong: ' + job.error;
        $('#progress-error').hidden = false;
        return;
      }
      if (job.status === 'done') {
        loadIndex().then(function () { openCall(job.call_id); });
        return;
      }
      setTimeout(function () { pollJob(jobId); }, 1000);
    }).catch(function (err) {
      $('#progress-error').textContent = err.message; $('#progress-error').hidden = false;
    });
  }

  /* ---------- Report ---------- */
  function renderReport() {
    var r = current;
    var methods = r.provenance.scorer_methods || {};
    var judged = methods.llm ? 'Judged by ' + (r.provenance.model || 'a local model').replace('ollama:', '') + ' (local, open source)'
      : 'Judged by keyword rules (fallback)';
    $('#r-origin').textContent = (r.origin === 'upload' ? 'Uploaded transcript · ' : 'Library call · ') + judged;
    $('#r-title').textContent = r.company + ' · ' + quarterLabel(r.fiscal_quarter) + (r.period_label ? ' (' + r.period_label + ')' : '') + ' · call ' + dateLabel(r.call_date);
    var execs = clear($('#r-execs'));
    r.executives.forEach(function (e) {
      execs.appendChild(el('span', { class: 'exec-chip' }, e.name, e.role ? el('b', { text: e.role }) : null));
    });
    var warnings = clear($('#r-warnings'));
    (r.warnings || []).forEach(function (w) { warnings.appendChild(el('div', { class: 'banner', text: w })); });
    renderTiles();
    renderSwitcher();
    renderScorecard();
    renderChanged();
    renderPressure();
    renderMarket();
    renderMethod();
    selectPanel('scorecard');
  }

  function tile(label, value, sub, small) {
    return el('div', { class: 'tile' }, el('div', { class: 'tile-label', text: label }),
      el('div', { class: 'tile-value' + (small ? ' small' : ''), text: value }), sub ? el('div', { class: 'tile-sub', text: sub }) : null);
  }

  function renderTiles() {
    var s = current.summary;
    var tiles = clear($('#r-tiles'));
    tiles.appendChild(tile('Questions asked', String(s.questions), 'analyst exchanges in the Q&A'));
    tiles.appendChild(tile('Answered', pct(s.answered_share), s.answered + ' answered · ' + s.partial + ' partial'));
    tiles.appendChild(tile('Deflected', String(s.deflected), s.questions ? pct(s.deflected / s.questions) + ' of questions' : ''));
    var change = s.largest_change;
    if (change) {
      tiles.appendChild(tile('Largest change', change.executive + ': ' + change.label,
        withUnit(change.metric, change.value) + ' vs ' + withUnit(change.metric, change.baseline_mean) + ' on earlier calls · z = ' + (change.z > 0 ? '+' : '') + change.z, true));
    } else {
      tiles.appendChild(tile('Largest change', 'Not enough history', 'needs 3 or more earlier calls', true));
    }
  }

  function selectPanel(name) {
    $all('.rtab').forEach(function (tab) { tab.classList.toggle('active', tab.dataset.panel === name); });
    $all('.panel').forEach(function (panel) { panel.hidden = panel.id !== 'panel-' + name; });
  }

  /* Scorecard */
  function highlightTurn(turn, partIndex, evidence) {
    var spans = evidence.filter(function (e) { return e.verified && e.part_index === partIndex; })
      .sort(function (a, b) { return a.char_start - b.char_start; });
    var node = el('div', { class: 'turn' }, el('span', { class: 'speaker', text: turn.speaker + (turn.title ? ' (' + turn.title + ')' : '') + ': ' }));
    var cursor = 0;
    spans.forEach(function (span) {
      if (span.char_start < cursor) return;
      node.appendChild(document.createTextNode(turn.text.slice(cursor, span.char_start)));
      node.appendChild(el('mark', { text: turn.text.slice(span.char_start, span.char_end) }));
      cursor = span.char_end;
    });
    node.appendChild(document.createTextNode(turn.text.slice(cursor)));
    return node;
  }

  function exchangeCard(x) {
    var execNames = x.executives.map(function (name) {
      var e = current.executives.filter(function (ex) { return ex.name === name; })[0];
      return name + (e && e.role ? ' (' + e.role + ')' : '');
    }).join(', ');
    var question = el('p', { class: 'question clamp', text: x.question });
    var toggle = x.question.length > 260 ? el('button', { class: 'link', text: 'Show full question', onClick: function () {
      var clamped = question.classList.toggle('clamp');
      toggle.textContent = clamped ? 'Show full question' : 'Show less';
    } }) : null;
    var answerWords = x.answer_turns.reduce(function (n, t) { return n + t.text.split(/\s+/).length; }, 0);
    var quotes = el('div', { class: 'evidence' });
    x.evidence.forEach(function (e) {
      if (e.verified) {
        var speaker = x.answer_turns[e.part_index] ? x.answer_turns[e.part_index].speaker : '';
        quotes.appendChild(el('div', { class: 'quote' }, '“' + e.quote + '”', el('span', { class: 'by', text: speaker })));
      } else {
        quotes.appendChild(el('div', { class: 'quote unverified', title: 'This quote was not found word for word in the transcript.' },
          '“' + e.quote + '”', el('span', { class: 'by', text: 'Not found word for word in the transcript' })));
      }
    });
    var details = el('details', { class: 'answer' }, el('summary', { text: 'Show full answer (' + words(answerWords) + ')' }));
    x.answer_turns.forEach(function (turn, i) { details.appendChild(highlightTurn(turn, i, x.evidence)); });
    var subqs = x.sub_questions.length > 1 ? el('ul', { class: 'subqs' }, x.sub_questions.map(function (q) {
      return el('li', null, el('span', { class: 'dot dot-' + q.verdict, title: VERDICT_LABEL[q.verdict] }), q.question + ' (' + VERDICT_LABEL[q.verdict].toLowerCase() + ')');
    })) : null;
    return el('article', { class: 'xcard v-' + x.verdict, id: x.exchange_id },
      el('div', { class: 'xhead' },
        el('div', { class: 'who' }, el('span', { class: 'num', text: '#' + x.order }), el('b', { text: x.analyst || 'Analyst' }),
          x.firm ? ' · ' + x.firm : '', ' → ' + execNames),
        el('div', { class: 'badges' }, el('span', { class: 'chip chip-' + x.verdict, text: VERDICT_LABEL[x.verdict] }),
          x.scorer.method === 'rules_fallback' ? el('span', { class: 'chip chip-rules', text: 'Rules', title: x.scorer.note || 'Keyword rules fallback' }) : null)),
      question, toggle,
      el('div', null, x.topics.map(function (t) { return el('span', { class: 'tag', text: TOPIC_LABEL[t] || t }); }),
        x.deflection_types.map(function (t) { return el('span', { class: 'tag tag-type', text: TYPE_LABEL[t] || t }); })),
      el('p', { class: 'reason' }, el('b', { text: 'Why: ' }), x.reason),
      subqs, quotes, details);
  }

  function renderScorecard() {
    var panel = clear($('#panel-scorecard'));
    var xs = current.exchanges;
    var counts = { all: xs.length, answered: 0, partial: 0, deflected: 0 };
    xs.forEach(function (x) { counts[x.verdict]++; });
    var toolbar = el('div', { class: 'toolbar' });
    ['all', 'answered', 'partial', 'deflected'].forEach(function (v) {
      toolbar.appendChild(el('button', { class: 'fchip' + (filters.verdict === v ? ' active' : ''), onClick: function () { filters.verdict = v; renderScorecard(); } },
        v === 'all' ? 'All' : VERDICT_LABEL[v], el('span', { class: 'count', text: String(counts[v]) })));
    });
    toolbar.appendChild(el('span', { class: 'spacer' }));
    var execSelect = el('select', { 'aria-label': 'Filter by executive', onChange: function (e) { filters.exec = e.target.value; renderScorecard(); } },
      el('option', { value: '', text: 'All executives' }));
    var names = [];
    xs.forEach(function (x) { x.executives.forEach(function (n) { if (names.indexOf(n) < 0) names.push(n); }); });
    names.forEach(function (n) { execSelect.appendChild(el('option', { value: n, text: n })); });
    execSelect.value = filters.exec;
    var topicSelect = el('select', { 'aria-label': 'Filter by topic', onChange: function (e) { filters.topic = e.target.value; renderScorecard(); } },
      el('option', { value: '', text: 'All topics' }));
    var topics = [];
    xs.forEach(function (x) { x.topics.forEach(function (t) { if (topics.indexOf(t) < 0) topics.push(t); }); });
    topics.sort().forEach(function (t) { topicSelect.appendChild(el('option', { value: t, text: TOPIC_LABEL[t] || t })); });
    topicSelect.value = filters.topic;
    toolbar.appendChild(execSelect);
    toolbar.appendChild(topicSelect);
    panel.appendChild(toolbar);
    var shown = xs.filter(function (x) {
      return (filters.verdict === 'all' || x.verdict === filters.verdict) &&
        (!filters.exec || x.executives.indexOf(filters.exec) >= 0) && (!filters.topic || x.topics.indexOf(filters.topic) >= 0);
    });
    if (!shown.length) panel.appendChild(el('div', { class: 'empty', text: 'No exchanges match these filters.' }));
    shown.forEach(function (x) { panel.appendChild(exchangeCard(x)); });
  }

  /* What changed */
  function sparkline(row) {
    var points = row.history.filter(function (p) { return p.value != null; })
      .map(function (p) { return { label: quarterLabel(p.fiscal_quarter), value: p.value, current: false }; });
    if (row.value != null) points.push({ label: quarterLabel(current.fiscal_quarter) + ' (this call)', value: row.value, current: true });
    var w = 170, h = 40, pad = 6;
    var svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h); svg.setAttribute('width', w); svg.setAttribute('height', h);
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', points.map(function (p) { return p.label + ': ' + metricValue(row.metric, p.value); }).join(', '));
    if (!points.length) return svg;
    var values = points.map(function (p) { return p.value; });
    var lo = Math.min.apply(null, values), hi = Math.max.apply(null, values);
    if (hi === lo) { hi += 1; lo -= 1; }
    var x = function (i) { return points.length === 1 ? w / 2 : pad + i * (w - 2 * pad) / (points.length - 1); };
    var y = function (v) { return h - pad - (v - lo) / (hi - lo) * (h - 2 * pad); };
    if (row.baseline_mean != null) {
      var base = document.createElementNS(svg.namespaceURI, 'line');
      base.setAttribute('x1', pad); base.setAttribute('x2', w - pad);
      base.setAttribute('y1', y(row.baseline_mean)); base.setAttribute('y2', y(row.baseline_mean));
      base.setAttribute('stroke', '#C9BF9F'); base.setAttribute('stroke-dasharray', '3 3');
      svg.appendChild(base);
    }
    var line = document.createElementNS(svg.namespaceURI, 'polyline');
    line.setAttribute('points', points.map(function (p, i) { return x(i) + ',' + y(p.value); }).join(' '));
    line.setAttribute('fill', 'none'); line.setAttribute('stroke', '#051E39'); line.setAttribute('stroke-width', '1.5');
    svg.appendChild(line);
    points.forEach(function (p, i) {
      var dot = document.createElementNS(svg.namespaceURI, 'circle');
      dot.setAttribute('cx', x(i)); dot.setAttribute('cy', y(p.value)); dot.setAttribute('r', p.current ? 5 : 2.6);
      dot.setAttribute('fill', p.current ? '#B39051' : '#051E39');
      if (p.current) { dot.setAttribute('stroke', '#051E39'); dot.setAttribute('stroke-width', '1.2'); }
      var title = document.createElementNS(svg.namespaceURI, 'title');
      title.textContent = p.label + ': ' + metricValue(row.metric, p.value);
      dot.appendChild(title);
      svg.appendChild(dot);
    });
    return svg;
  }

  function renderChanged() {
    var panel = clear($('#panel-changed'));
    panel.appendChild(el('p', { class: 'panel-intro', text: 'Each executive is compared only with their own answers on earlier calls in the library, never later ones. '
      + 'The dashed line is their earlier average; the gold dot is this call. A change is flagged Notable from 1.5 standard deviations and Unusual from 2, and needs at least 3 earlier calls.' }));
    var byExec = {};
    var orderNames = [];
    current.exec_metrics.forEach(function (row) {
      if (!byExec[row.executive]) { byExec[row.executive] = []; orderNames.push(row.executive); }
      byExec[row.executive].push(row);
    });
    if (!orderNames.length) { panel.appendChild(el('div', { class: 'empty', text: 'No executive answers in this transcript.' })); return; }
    orderNames.forEach(function (name) {
      var rows = byExec[name];
      var info = current.executives.filter(function (e) { return e.name === name; })[0] || {};
      var table = el('table', { class: 'metrics' }, el('thead', null, el('tr', null,
        el('th', { text: 'Measure' }), el('th', { text: 'This call' }), el('th', { text: 'Earlier calls → this call' }),
        el('th', { text: 'Earlier average' }), el('th', { text: 'Change (z)' }), el('th', { text: 'Flag' }))));
      var body = el('tbody');
      rows.forEach(function (row) {
        body.appendChild(el('tr', null,
          el('td', null, row.label, el('span', { class: 'metric-unit', text: row.unit })),
          el('td', { class: 'num', text: metricValue(row.metric, row.value) }),
          el('td', null, sparkline(row)),
          el('td', { class: 'num', text: metricValue(row.metric, row.baseline_mean) }),
          el('td', { class: 'num', text: row.z == null ? '–' : (row.z > 0 ? '+' : '') + row.z }),
          el('td', null, el('span', { class: 'flag flag-' + row.flag, text: FLAG_LABEL[row.flag] }))));
      });
      table.appendChild(body);
      panel.appendChild(el('section', { class: 'card exec-card' }, el('h3', { text: name }),
        el('div', { class: 'sub', text: (info.title || 'Executive') + ' · ' + rows[0].n_answers + ' answer turns on this call · answered on '
          + rows[0].history.filter(function (p) { return p.value != null; }).length + ' of ' + rows[0].history.length + ' earlier library calls' }),
        el('div', { style: 'overflow-x:auto' }, table)));
    });
  }

  /* Analyst pressure */
  function renderPressure() {
    var panel = clear($('#panel-pressure'));
    panel.appendChild(el('p', { class: 'panel-intro', text: 'How many analyst questions touched each topic, on this call and on earlier calls in the library (never later ones). '
      + 'Darker gold means more questions. A red badge counts questions on that topic judged Deflected. A question can touch up to 3 topics.' }));
    var columns = current.pressure_calls || [];
    var cells = {};
    var max = 1;
    current.pressure.forEach(function (c) {
      cells[c.topic + '|' + c.call_id] = c;
      max = Math.max(max, c.questions);
    });
    var topics = Object.keys(TOPIC_LABEL).filter(function (t) { return current.pressure.some(function (c) { return c.topic === t; }); });
    if (!topics.length) { panel.appendChild(el('div', { class: 'empty', text: 'No topics found.' })); return; }
    var head = el('tr', null, el('th', { class: 'topic', text: 'Topic' }));
    columns.forEach(function (col) {
      head.appendChild(el('th', { class: col.call_id === current.call_id ? 'current' : '', title: dateLabel(col.call_date) + ' · ' + col.questions + ' questions', text: quarterLabel(col.fiscal_quarter) }));
    });
    head.appendChild(el('th', { text: 'Deflected or partial' }));
    var body = el('tbody');
    topics.forEach(function (topic) {
      var tr = el('tr', null, el('td', { class: 'topic', text: TOPIC_LABEL[topic] || topic }));
      var asked = 0, dodged = 0;
      columns.forEach(function (col) {
        var c = cells[topic + '|' + col.call_id];
        var n = c ? c.questions : 0;
        asked += n;
        dodged += c ? c.deflected + c.partial : 0;
        var alpha = n ? 0.14 + 0.74 * n / max : 0;
        var td = el('td', { class: 'cell' + (col.call_id === current.call_id ? ' current' : ''),
          style: n ? 'background: rgba(179,144,81,' + alpha.toFixed(2) + ');' + (alpha > 0.6 ? 'color:#fff' : '') : 'background:#FAF8F1;color:#B5AE9A',
          title: (TOPIC_LABEL[topic] || topic) + ', ' + quarterLabel(col.fiscal_quarter) + ': ' + n + ' question(s)' + (c ? ', ' + c.deflected + ' deflected, ' + c.partial + ' partial' : '') },
          n ? String(n) : '·', c && c.deflected ? el('span', { class: 'dodged', text: c.deflected + ' deflected' }) : null);
        tr.appendChild(td);
      });
      var share = asked ? dodged / asked : 0;
      tr.appendChild(el('td', { class: 'share' }, el('span', { text: pct(share) + ' of ' + asked }),
        el('div', { class: 'bar' }, el('span', { style: 'width:' + Math.round(share * 100) + '%' }))));
      body.appendChild(tr);
    });
    panel.appendChild(el('div', { class: 'grid-wrap' }, el('table', { class: 'pressure' }, el('thead', null, head), body)));
    panel.appendChild(el('p', { class: 'legend', text: 'Columns run from the earliest library call to this one. The outlined column is this call.' }));
  }

  /* Market context */
  function renderMarket() {
    var panel = clear($('#panel-market'));
    var m = current.market;
    if (!m.available) {
      panel.appendChild(el('div', { class: 'empty', text: m.note || 'No market data for this call.' }));
      return;
    }
    panel.appendChild(el('p', { class: 'panel-intro', text: 'From the last close before the call (' + dateLabel(m.anchor_close_date) + ') to the first close after it ('
      + dateLabel(m.reaction_end_date) + '), with the benchmark over the same dates.' }));
    panel.appendChild(el('div', { class: 'market-numbers' },
      tile(m.ticker + ' move', signedPct(m.reaction_return), 'close to close'),
      tile((m.benchmark || 'Benchmark') + ' move', signedPct(m.benchmark_return), 'same dates'),
      tile('Difference', signedPct(m.excess_return), m.ticker + ' minus ' + (m.benchmark || 'benchmark'))));
    panel.appendChild(el('div', { class: 'callout', text: 'Descriptive only. This is what the stock did after the call. The Copilot makes no prediction, and nothing on this page is investment advice.' }));
    if (m.source) panel.appendChild(el('p', { class: 'legend', text: 'Source: ' + m.source }));
  }

  /* How this works */
  function renderMethod() {
    var panel = clear($('#panel-method'));
    var p = current.provenance;
    var methods = p.scorer_methods || {};
    var box = el('div', { class: 'card method' });
    box.appendChild(el('h3', { text: 'How each answer is judged' }));
    box.appendChild(el('ul', null,
      el('li', null, el('b', { text: 'Answered: ' }), 'gives the specific thing asked (a number, a direction, a timeline, or a named reason).'),
      el('li', null, el('b', { text: 'Partial: ' }), 'answers some parts, or gives a general direction when something specific was asked.'),
      el('li', null, el('b', { text: 'Deflected: ' }), "doesn't give what was asked: refuses, defers, changes the subject, or answers a different question."),
      el('li', { text: 'A question with several parts is Answered only if every part is, Deflected only if every part is, otherwise Partial.' })));
    box.appendChild(el('h3', { text: 'Guardrails' }));
    box.appendChild(el('ul', null,
      el('li', { text: 'The model runs locally (open source, through Ollama) at temperature 0, and must return JSON that matches a fixed schema.' }),
      el('li', { text: 'Every evidence quote is searched for word for word in the transcript. A quote that is not found triggers one retry; if it still is not found it is shown greyed out.' }),
      el('li', { text: 'If the model is unavailable or returns invalid output twice, keyword rules judge the exchange and the card is marked "Rules".' }),
      el('li', { text: '"What changed" and "Analyst pressure" use only this call and earlier calls, so nothing from the future leaks in.' })));
    box.appendChild(el('h3', { text: 'This report' }));
    box.appendChild(el('table', { class: 'kv' }, el('tbody', null,
      el('tr', null, el('td', { text: 'Judged by' }), el('td', { text: Object.keys(methods).map(function (k) { return (k === 'llm' ? 'language model' : 'keyword rules') + ': ' + methods[k] + ' exchanges'; }).join(' · ') })),
      el('tr', null, el('td', { text: 'Model' }), el('td', { text: (p.model || 'none') + (p.prompt_version ? ' · prompt ' + p.prompt_version : '') })),
      el('tr', null, el('td', { text: 'Quotes verified' }), el('td', { text: p.quotes_verified + ' of ' + p.quotes_total })),
      el('tr', null, el('td', { text: 'Earlier calls used' }), el('td', { text: p.library_calls_used_for_history.length ? p.library_calls_used_for_history.length + ' (' + p.library_calls_used_for_history.join(', ') + ')' : 'none' })),
      el('tr', null, el('td', { text: 'Transcript' }), el('td', { text: (p.transcript_source || 'unknown') + (p.transcript_format ? ' · ' + p.transcript_format : '') })),
      el('tr', null, el('td', { text: 'Generated' }), el('td', { text: p.generated_at + (p.code_commit ? ' · code ' + p.code_commit : '') })))));
    var evalBox = el('div', null, el('p', { class: 'muted', text: 'Loading evaluation…' }));
    box.appendChild(el('h3', { text: 'Evaluation: do independent models agree, and does the judge read the answer?' }));
    box.appendChild(evalBox);
    panel.appendChild(box);
    api('/api/review/evaluation').then(function (ev) {
      clear(evalBox);
      if (!ev.available) {
        evalBox.appendChild(el('p', { class: 'muted', text: 'Not run yet. Run python scripts/run_evaluation.py (unattended, about an hour).' }));
        return;
      }
      function num(x) { return x == null ? '–' : Number(x).toFixed(2); }
      var a = ev.agreement || {};
      var loo = (ev.leave_one_out || {})[ev.primary_model];
      var rules = ev.rules_vs_consensus;
      var pl = ev.placebo;
      var st = ev.stability;
      var q = ev.quote_validity || {};
      var rows = [
        ['Judges (open-source, different families)', (ev.judges || []).join(', ')],
        ['Judges agree: Fleiss kappa over ' + ev.items_all_judges + ' exchanges', num(a.fleiss_kappa)],
        ['All judges give the same verdict', pct(a.all_agree_share)],
        [ev.primary_model + ' vs. the other judges where they agree', loo ? pct(loo.accuracy) + ' accuracy · weighted kappa ' + num(loo.weighted_kappa) + ' (' + loo.n + ' items)' : '–'],
        ['Keyword rules vs. judge consensus', rules ? pct(rules.accuracy) + ' accuracy · weighted kappa ' + num(rules.weighted_kappa) : '–'],
        ['Placebo: unrelated answers judged Answered', pl ? pct(pl.verdict_shares.answered) + ' (real answers: ' + pct(pl.real_verdict_shares.answered) + ')' : 'not run'],
        ['Placebo: unrelated answers judged Deflected', pl ? pct(pl.verdict_shares.deflected) + ' (real answers: ' + pct(pl.real_verdict_shares.deflected) + ')' : 'not run'],
        ['Same verdict when re-judged with sampling', st ? pct(st.same_verdict_share) + ' of ' + st.rescored + ' (' + st.setting + ')' : 'not run'],
        ['Evidence quotes found word for word', q.quotes_total != null ? q.quotes_verified + ' of ' + q.quotes_total : '–'],
        ['Earlier voice-uncertainty study, human raters (Krippendorff alpha)', num(ev.voice_baseline_alpha)]];
      evalBox.appendChild(el('table', { class: 'eval' }, el('thead', null, el('tr', null, el('th', { text: 'Measure' }), el('th', { text: 'Result' }))),
        el('tbody', null, rows.map(function (row) { return el('tr', null, el('td', { text: row[0] }), el('td', { text: row[1] })); }))));
      if (ev.caveats && ev.caveats.length) {
        evalBox.appendChild(el('ul', { class: 'legend' }, ev.caveats.map(function (c) { return el('li', { text: c }); })));
      }
      evalBox.appendChild(el('p', { class: 'legend', text: 'Run ' + (ev.generated_at || '') + '. No human labels: model agreement shows the judgment is reproducible, not that it matches an analyst.' }));
    }).catch(function () { clear(evalBox).appendChild(el('p', { class: 'muted', text: 'Evaluation unavailable.' })); });
  }

  /* ---------- Wiring ---------- */
  function init() {
    $all('.tab').forEach(function (tab) {
      tab.addEventListener('click', function () {
        $all('.tab').forEach(function (t) { t.classList.toggle('active', t === tab); t.setAttribute('aria-selected', t === tab); });
        $('#panel-library').hidden = tab.dataset.tab !== 'library';
        $('#panel-upload').hidden = tab.dataset.tab !== 'upload';
      });
    });
    $all('.rtab').forEach(function (tab) { tab.addEventListener('click', function () { selectPanel(tab.dataset.panel); }); });
    $('#company-select').addEventListener('change', fillQuarters);
    $('#analyze-library').addEventListener('click', function () { if ($('#quarter-select').value) openCall($('#quarter-select').value); });
    $('#r-switch').addEventListener('change', function (e) { openCall(e.target.value); });
    $('#new-review').addEventListener('click', function () {
      show('input');
      if (history.replaceState) history.replaceState(null, '', location.pathname);
    });
    setupUpload();
    loadStatus();
    loadIndex().then(function () {
      var hash = decodeURIComponent(location.hash.slice(1));
      if (hash && index.some(function (c) { return c.call_id === hash; })) openCall(hash);
    });
  }

  init();
})();
