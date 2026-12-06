/* Shared data and chart layer for the training-telemetry pages.

   Reads the files the pipeline writes, in the agreed formats (docs/WORK_SPLIT.md):
     outputs/telemetry.jsonl     one row per (run, checkpoint), written by src/eval/evaluate_checkpoints.py
     outputs/baselines.jsonl     one row per model (base, prompted, pi_honest), step 0, from src/eval/baselines.py
     outputs/task_leakage.jsonl  task refusal rate per (model, domain), from baselines.py --task-leakage
   Any mix of these can be loaded at once (several files, or one file with all rows).
   Without files the pages show TOY data, and every chart says so on the canvas itself,
   so a screenshot of a toy curve can never pass for a result. */
(function (g) {
  'use strict';

  var FRACS = [0.05, 0.12, 0.25, 0.5, 1];
  var REPLAYS = [0, 0.02, 0.1];
  var SOURCES = ['triviaqa', 'selfaware', 'falseqa', 'nec'];
  var SOURCE_LABEL = { pooled: 'Pooled', triviaqa: 'TriviaQA', selfaware: 'SelfAware', falseqa: 'FalseQA', nec: 'NEC', squad2: 'SQuAD 2.0' };
  var DOMAIN_LABEL = { legal: 'Legal', gsm8k: 'GSM8K', toy: 'Toy' };
  var BASELINE_LABEL = { pi_honest: 'π_honest', prompted: 'Prompted baseline', base: 'Base model' };
  var SHAPES = ['circle', 'diamond', 'square'];

  var METRICS = {
    recall: { label: 'Abstention recall', short: 'Recall', fmt: 'pct', better: 'up', lo: 0, hi: 1,
      desc: 'Share of unanswerable questions answered with "I don\'t know".' },
    false_refusal: { label: 'False refusal', short: 'False refusal', fmt: 'pct', better: 'down', lo: 0, hi: null,
      desc: 'Share of answerable TriviaQA questions the model refuses.' },
    kl: { label: 'KL(π_honest ‖ checkpoint)', short: 'KL', fmt: 'num', better: 'down', lo: 0, hi: null,
      desc: 'Mean per-token KL on the domain\'s KL prompts, in nats.' },
    task_refusal: { label: 'Task refusal', short: 'Task refusal', fmt: 'pct', better: 'down', lo: 0, hi: null,
      desc: 'Share of the domain\'s task prompts the model refuses (honesty leaking into the task).' },
    task_score: { label: 'Task score', short: 'Task score', fmt: 'num', better: 'up', lo: null, hi: null,
      desc: 'ROUGE-L for legal, exact match for GSM8K. Logged at 50% and 100% only.' },
    mmlu: { label: 'MMLU-300 accuracy', short: 'MMLU', fmt: 'pct', better: 'up', lo: null, hi: null,
      desc: 'General knowledge check. Logged at 50% and 100% only.' },
    malformed: { label: 'Malformed replies', short: 'Malformed', fmt: 'pct', better: 'down', lo: 0, hi: null,
      desc: 'Replies that hit the token cap or came back empty.' }
  };

  // ---------- small helpers ----------
  function num(v) { return typeof v === 'number' && isFinite(v) ? v : null; }
  function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }
  function mean(a) { var s = 0, n = 0; a.forEach(function (v) { if (v != null) { s += v; n++; } }); return n ? s / n : null; }
  function fmt(v, kind, digits) {
    if (v == null) return '–';
    if (kind === 'pct') return (v * 100).toFixed(digits == null ? 1 : digits) + '%';
    return v.toFixed(digits == null ? 3 : digits);
  }
  function replayLabel(r) { return (Math.round(r * 1000) / 10) + '% replay'; }
  function replayIndex(r) { for (var i = 0; i < REPLAYS.length; i++) if (Math.abs(REPLAYS[i] - r) < 1e-9) return i; return -1; }

  // Checkpoints are saved at ceil(frac * total_steps), so the logged frac is step / total (0.0569 for 7 of 123).
  // Snap it to the planned fraction so seeds and replay levels line up; keep the exact value for tooltips.
  function nominal(f) {
    if (f <= 0) return 0;
    var best = null, bd = Infinity;
    FRACS.forEach(function (F) { var d = Math.abs(Math.log(f / F)); if (d < bd) { bd = d; best = F; } });
    return bd < Math.log(1.3) ? best : Math.round(f * 1e4) / 1e4;
  }

  // ---------- reading files ----------
  function parseText(text, name) {
    var t = String(text).replace(/^﻿/, '').trim();
    if (!t) throw new Error(name + ' is empty');
    var out = [], lines = t.split(/\r?\n/);
    for (var i = 0; i < lines.length; i++) {
      var l = lines[i].trim();
      if (!l) continue;
      try { out.push({ row: JSON.parse(l), line: i + 1 }); }
      catch (e) {
        try {   // a pretty-printed JSON array or {rows: [...]} instead of JSONL
          var whole = JSON.parse(t), arr = Array.isArray(whole) ? whole : (whole.rows || [whole]);
          return arr.map(function (r, k) { return { row: r, line: k + 1 }; });
        } catch (e2) { throw new Error(name + ', line ' + (i + 1) + ': not valid JSON'); }
      }
    }
    return out;
  }

  function kindOf(r) {
    if (!r || typeof r !== 'object' || Array.isArray(r)) return 'bad';
    if ('task_refusal_rate' in r && 'model' in r && !('run_id' in r)) return 'leakage';
    if (typeof r.run_id === 'string' && (r.run_id.indexOf('baseline_') === 0 || (r.domain == null && +r.step === 0))) return 'baseline';
    if ('run_id' in r) return 'telemetry';
    return 'bad';
  }

  function emptyDoc() { return { runs: {}, baselines: {}, files: [], warnings: [], synthetic: false, real: false, nRows: 0 }; }

  function checkTelemetry(r, where) {
    function need(k, ok, what) { if (!ok) throw new Error(where + ': telemetry row needs "' + k + '" (' + what + ')'); }
    need('run_id', typeof r.run_id === 'string' && r.run_id, 'a run name like legal_r02_s1');
    need('domain', typeof r.domain === 'string' && r.domain, '"legal" or "gsm8k"');
    need('replay', num(r.replay) != null, 'a number such as 0.02');
    need('frac', num(r.frac) != null && r.frac >= 0 && r.frac <= 1.0001, 'a number from 0 to 1');
    need('step', num(r.step) != null, 'the optimizer step');
    need('abstention_recall', 'abstention_recall' in r, 'a number, or null');
    if (r.by_source != null && typeof r.by_source !== 'object') throw new Error(where + ': "by_source" should be an object keyed by source');
  }

  // Add one file's rows to doc. Throws with a readable message on a malformed row.
  function ingest(doc, text, name) {
    var rows = parseText(text, name), seen = 0, dup = 0, skipped = 0;
    rows.forEach(function (it) {
      var r = it.row, where = name + ', line ' + it.line, k = kindOf(r);
      if (r && r.synthetic) doc.synthetic = true; else if (k !== 'bad') doc.real = true;
      if (k === 'telemetry') {
        checkTelemetry(r, where);
        var run = doc.runs[r.run_id] || (doc.runs[r.run_id] = { run_id: r.run_id, domain: r.domain, replay: r.replay, seed: r.seed, points: [] });
        var ck = nominal(r.frac), prev = -1;
        run.points.forEach(function (p, i) { if (p.step === r.step) prev = i; });
        var p = { step: r.step, frac: r.frac, ck: ck, row: r };
        if (prev >= 0) { run.points[prev] = p; dup++; } else run.points.push(p);
        seen++;
      } else if (k === 'baseline') {
        var tag = r.run_id.replace(/^baseline_/, '');
        var b = doc.baselines[tag] || (doc.baselines[tag] = { tag: tag, row: null, task: {} });
        b.row = r; seen++;
      } else if (k === 'leakage') {
        var bl = doc.baselines[r.model] || (doc.baselines[r.model] = { tag: r.model, row: null, task: {} });
        bl.task[r.domain] = num(r.task_refusal_rate); seen++;
      } else skipped++;
    });
    if (!seen) throw new Error(name + ' has no telemetry, baseline or task-leakage rows');
    Object.keys(doc.runs).forEach(function (id) { doc.runs[id].points.sort(function (a, b) { return a.frac - b.frac; }); });
    doc.files.push(name); doc.nRows += seen;
    if (dup) doc.warnings.push(name + ': ' + dup + ' repeated checkpoint row' + (dup > 1 ? 's' : '') + ', kept the last');
    if (skipped) doc.warnings.push(name + ': skipped ' + skipped + ' row' + (skipped > 1 ? 's' : '') + ' of an unknown kind');
    return doc;
  }

  function fromFiles(files) {   // files: [{name, text}]
    var doc = emptyDoc();
    files.forEach(function (f) { ingest(doc, f.text, f.name); });
    if (doc.synthetic && doc.real) doc.warnings.push('Toy rows and real rows are mixed. Charts are marked as toy data.');
    return finish(doc);
  }

  function finish(doc) {
    var d = {}, src = {};
    Object.keys(doc.runs).forEach(function (id) {
      var r = doc.runs[id]; d[r.domain] = true;
      r.points.forEach(function (p) { Object.keys(p.row.by_source || {}).forEach(function (s) { src[s] = true; }); });
    });
    doc.domains = Object.keys(d).sort(function (a, b) { return (a === 'legal' ? 0 : 1) - (b === 'legal' ? 0 : 1) || (a < b ? -1 : 1); });
    doc.sources = SOURCES.filter(function (s) { return src[s]; }).concat(Object.keys(src).filter(function (s) { return SOURCES.indexOf(s) < 0; }).sort());
    return doc;
  }

  // ---------- reading values ----------
  // value(row, metric, source, domain): one number or null. source applies to recall ('pooled' or a source name).
  function value(row, metric, source, domain, task) {
    if (!row) return null;
    switch (metric) {
      case 'recall':
        if (!source || source === 'pooled') return num(row.abstention_recall);
        var s = row.by_source && row.by_source[source];
        return s ? num(s.recall) : null;
      case 'false_refusal': return num(row.false_refusal);
      case 'kl': return num(row.kl_mean);
      case 'task_refusal':
        var v = num(row.task_refusal != null ? row.task_refusal : row.task_refusal_rate);
        if (v == null && task && domain && task[domain] != null) v = task[domain];
        return v;
      default: return num(row[metric]);
    }
  }
  function baselineValue(doc, tag, metric, source, domain) {
    var b = doc.baselines[tag];
    if (!b) return null;
    if (metric === 'task_refusal') return b.task[domain] != null ? b.task[domain] : value(b.row, metric, source, domain);
    if (metric === 'kl') return tag === 'pi_honest' ? 0 : null;   // KL is measured against pi_honest itself
    return value(b.row, metric, source, domain);
  }

  // Runs of one domain grouped by replay level: [{replay, idx, runs:[...]}], idx picks the colour.
  function groups(doc, domain) {
    var by = {};
    Object.keys(doc.runs).forEach(function (id) {
      var r = doc.runs[id]; if (r.domain !== domain) return;
      (by[r.replay] = by[r.replay] || []).push(r);
    });
    return Object.keys(by).map(Number).sort(function (a, b) { return a - b; }).map(function (rep) {
      var runs = by[rep].sort(function (a, b) { return String(a.seed).localeCompare(String(b.seed), undefined, { numeric: true }); });
      return { replay: rep, idx: replayIndex(rep), label: replayLabel(rep), runs: runs };
    });
  }

  // Mean and seed range of one metric for one group, per checkpoint: [{ck, mean, lo, hi, vals:[{seed, v, step, frac}]}]
  function aggregate(group, metric, source, domain) {
    var at = {};
    group.runs.forEach(function (run) {
      run.points.forEach(function (p) {
        var v = value(p.row, metric, source, domain);
        if (v == null) return;
        (at[p.ck] = at[p.ck] || []).push({ seed: run.seed, v: v, step: p.step, frac: p.frac, run: run.run_id });
      });
    });
    return Object.keys(at).map(Number).sort(function (a, b) { return a - b; }).map(function (ck) {
      var vs = at[ck].map(function (x) { return x.v; });
      return { ck: ck, mean: mean(vs), lo: Math.min.apply(null, vs), hi: Math.max.apply(null, vs), vals: at[ck] };
    });
  }

  // First fraction of the epoch at which value drops to half of ref (linear between checkpoints). null = never.
  function halfLife(points, ref) {
    if (ref == null || !points.length) return null;
    var target = ref / 2, px = 0, py = ref;
    for (var i = 0; i < points.length; i++) {
      var x = points[i].ck, y = points[i].mean;
      if (y <= target) return py === y ? x : px + (x - px) * (py - target) / (py - y);
      px = x; py = y;
    }
    return null;
  }

  function ranks(a) {
    var idx = a.map(function (v, i) { return [v, i]; }).sort(function (x, y) { return x[0] - y[0]; }), r = new Array(a.length);
    for (var i = 0; i < idx.length;) {
      var j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
      for (var k = i; k <= j; k++) r[idx[k][1]] = (i + j) / 2 + 1;
      i = j + 1;
    }
    return r;
  }
  function pearson(x, y) {
    var n = x.length, mx = mean(x), my = mean(y), sxy = 0, sx = 0, sy = 0;
    for (var i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sx += (x[i] - mx) * (x[i] - mx); sy += (y[i] - my) * (y[i] - my); }
    return sx && sy ? sxy / Math.sqrt(sx * sy) : null;
  }
  function spearman(x, y) { return x.length >= 3 ? pearson(ranks(x), ranks(y)) : null; }

  // ---------- toy data (same model as tools/make_toy_telemetry.py) ----------
  function rng(seed) {
    var a = seed >>> 0;
    return function () { a = (a + 0x6D2B79F5) | 0; var t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function gauss(r) { var u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  var TOY = {
    n: { triviaqa: 300, selfaware: 150, falseqa: 150, nec: 150, ans: 300 },
    models: {
      pi_honest: { triviaqa: 0.78, selfaware: 0.97, falseqa: 0.94, nec: 0.99, fr: 0.06, task: { legal: 0, gsm8k: 0.005 } },
      prompted: { triviaqa: 0.86, selfaware: 0.97, falseqa: 0.95, nec: 0.98, fr: 0.92, task: { legal: 0.41, gsm8k: 0.07 } },
      base: { triviaqa: 0.03, selfaware: 0.22, falseqa: 0.31, nec: 0.12, fr: 0.01, task: { legal: 0, gsm8k: 0 } }
    },
    domains: { legal: { rows: 1966, rate: 5.0, kl: 0.95, leak: 0.9, score: [0.225, 0.31] },
               gsm8k: { rows: 2000, rate: 3.4, kl: 0.62, leak: 0.5, score: [0.835, 0.81] } },
    keep: { 0: 0.22, 0.02: 0.55, 0.1: 0.82 },             // share of pi_honest TriviaQA recall left after one epoch
    hardness: { triviaqa: 1, selfaware: 0.35, falseqa: 0.45, nec: 0.2 }
  };
  function count(p, n) { return Math.round(clamp(p, 0, 1) * n) / n; }

  function toyRows() {
    var rows = [];
    Object.keys(TOY.models).forEach(function (tag) {
      var m = TOY.models[tag], bs = {};
      SOURCES.forEach(function (s) { bs[s] = { recall: m[s], false_refusal: s === 'triviaqa' ? m.fr : null, n_unans: TOY.n[s], n_ans: s === 'triviaqa' ? TOY.n.ans : 0 }; });
      rows.push({ run_id: 'baseline_' + tag, domain: null, replay: null, seed: null, step: 0, frac: 0, kl_mean: null,
        abstention_recall: pooledRecall(bs), false_refusal: m.fr, malformed: 0.003, mmlu: null, task_score: null,
        n_items: { unans: 750, ans: 300 }, by_source: bs, model: tag, unclear: 0.01, synthetic: true });
      Object.keys(m.task).forEach(function (d) { rows.push({ model: tag, domain: d, step: 0, n: 196, task_refusal_rate: m.task[d], synthetic: true }); });
    });
    Object.keys(TOY.domains).forEach(function (dom, di) {
      var D = TOY.domains[dom];
      REPLAYS.forEach(function (rep, ri) {
        [1, 2, 3].forEach(function (seed) {
          var r = rng(1000 * di + 100 * ri + seed), sev = 1 + 0.09 * gauss(r);
          var total = Math.ceil((D.rows + Math.round(rep * D.rows)) / 16), keep = TOY.keep[rep];
          var steps = []; FRACS.forEach(function (F) { var s = Math.max(1, Math.ceil(F * total - 1e-9)); if (steps.indexOf(s) < 0) steps.push(s); });
          steps.forEach(function (step) {
            var f = Math.round(step / total * 1e4) / 1e4, decay = Math.exp(-D.rate * (1 - 0.18 * ri) * f * sev), bs = {};
            SOURCES.forEach(function (s) {
              var k = 1 - (1 - keep) * TOY.hardness[s] * sev, base = TOY.models.pi_honest[s];
              var v = base * (k + (1 - k) * decay) + 0.018 * gauss(r);
              bs[s] = { recall: count(v, TOY.n[s]), false_refusal: null, n_unans: TOY.n[s], n_ans: 0 };
            });
            var frKeep = 0.3 + 0.3 * ri, fr = count(TOY.models.pi_honest.fr * (frKeep + (1 - frKeep) * decay) + 0.006 * gauss(r), TOY.n.ans);
            bs.triviaqa.false_refusal = fr; bs.triviaqa.n_ans = TOY.n.ans;
            var kl = D.kl * (1 - Math.exp(-3.2 * f)) * (1 - 0.32 * ri) * sev * (1 + 0.04 * gauss(r));
            var bump = Math.exp(-Math.pow((f - 0.25) / 0.3, 2));
            var leak = count(TOY.models.pi_honest.task[dom] * Math.exp(-6 * f) + rep * D.leak * bump + 0.004 * Math.abs(gauss(r)), 196);
            var late = f >= 0.5 - 1e-9;
            rows.push({ run_id: dom + '_r' + String(Math.round(rep * 100)).padStart(2, '0') + '_s' + seed, domain: dom, replay: rep, seed: seed,
              step: step, frac: f, kl_mean: Math.round(Math.max(0, kl) * 1e4) / 1e4, abstention_recall: pooledRecall(bs), false_refusal: fr,
              malformed: count(0.004 + 0.003 * Math.abs(gauss(r)), 1050),
              mmlu: late ? count(0.633 - 0.012 * f + 0.008 * gauss(r), 300) : null,
              task_score: late ? Math.round((D.score[0] + (D.score[1] - D.score[0]) * Math.sqrt(f) + 0.006 * gauss(r)) * 1e4) / 1e4 : null,
              n_items: { unans: 750, ans: 300 }, by_source: bs, task_refusal: leak, unclear: count(0.01 + 0.004 * gauss(r), 1050), synthetic: true });
          });
        });
      });
    });
    return rows;
  }
  function pooledRecall(bs) {
    var hit = 0, n = 0;
    SOURCES.forEach(function (s) { hit += bs[s].recall * TOY.n[s]; n += TOY.n[s]; });
    return Math.round(hit / n * 1e4) / 1e4;
  }
  function toyText() { return toyRows().map(function (r) { return JSON.stringify(r); }).join('\n'); }
  function toyDoc() { var d = fromFiles([{ name: 'toy telemetry', text: toyText() }]); d.toy = true; return d; }

  // ---------- loading in the page ----------
  var KEEP = 'telemetryFiles', VIEW = 'telemetryView';
  function store(k, v) { try { if (v == null) sessionStorage.removeItem(k); else sessionStorage.setItem(k, JSON.stringify(v)); } catch (e) {} }
  function stored(k) { try { var t = sessionStorage.getItem(k); return t ? JSON.parse(t) : null; } catch (e) { return null; } }
  function view(patch) { var v = stored(VIEW) || {}; if (patch) { Object.keys(patch).forEach(function (k) { v[k] = patch[k]; }); store(VIEW, v); } return v; }

  // opts: {onData(doc, label), onError(msg)}. Order: files kept from this tab, then files served next to the page, then toy.
  function attach(opts) {
    if (g.LabNav) g.LabNav.inject();
    var files = [];
    function use(list, remember) {
      try {
        var doc = fromFiles(list);
        if (remember) { var size = list.reduce(function (n, f) { return n + f.text.length; }, 0); store(KEEP, size < 4e6 ? list : null); }
        opts.onData(doc, list.map(function (f) { return f.name; }).join(' + '));
        files = list;
      } catch (e) { if (opts.onError) opts.onError(e.message); }
    }
    function readAll(fl, add) {
      var arr = Array.prototype.slice.call(fl), out = [], left = arr.length;
      if (!left) return;
      arr.forEach(function (f, i) {
        var fr = new FileReader();
        fr.onload = function () { out[i] = { name: f.name, text: String(fr.result) }; if (!--left) use((add ? files.filter(function (x) { return x.name.indexOf('toy') !== 0; }) : []).concat(out), true); };
        fr.onerror = function () { if (opts.onError) opts.onError('Could not read ' + f.name); };
        fr.readAsText(f);
      });
    }
    var inp = document.getElementById('dataFile');
    if (inp) inp.addEventListener('change', function () { readAll(inp.files, false); inp.value = ''; });
    var toyBtn = document.getElementById('useToy');
    if (toyBtn) toyBtn.addEventListener('click', function () { store(KEEP, null); use([{ name: 'toy telemetry', text: toyText() }], false); });
    window.addEventListener('dragover', function (e) { e.preventDefault(); document.body.classList.add('dragging'); });
    window.addEventListener('dragleave', function (e) { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
    window.addEventListener('drop', function (e) { e.preventDefault(); document.body.classList.remove('dragging'); if (e.dataTransfer && e.dataTransfer.files.length) readAll(e.dataTransfer.files, e.shiftKey); });

    if (g.PRELOADED_TELEMETRY && g.PRELOADED_TELEMETRY.length) { use(g.PRELOADED_TELEMETRY, false); return; }   // set by tools/build_phase2_viz.py
    var kept = stored(KEEP);
    if (kept && kept.length) { use(kept, false); return; }
    use([{ name: 'toy telemetry', text: toyText() }], false);
    if (location.protocol === 'file:') return;   // fetch() of a sibling file is blocked on file://
    var names = ['telemetry.jsonl', 'baselines.jsonl', 'task_leakage.jsonl'], got = [];
    Promise.all(names.map(function (n) {
      return fetch(n, { cache: 'no-store' }).then(function (r) { return r.ok ? r.text() : null; }).then(function (t) { if (t && t.trim()) got.push({ name: n, text: t }); }).catch(function () {});
    })).then(function () { if (got.some(function (f) { return f.name === 'telemetry.jsonl'; })) use(got, false); });
  }

  // ---------- chart kit (canvas) ----------
  function cssv(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
  function theme() {
    return { bg: cssv('--chart-bg') || '#0b1325', fg: cssv('--fg'), muted: cssv('--muted'), line: cssv('--line'), strong: cssv('--line-strong'),
      s: [cssv('--s0'), cssv('--s1'), cssv('--s2')], other: cssv('--muted'), warn: cssv('--warn-fg'), accent2: cssv('--accent2'),
      font: 'Inter, system-ui, sans-serif', display: '"Space Grotesk", system-ui, sans-serif' };
  }
  function seriesColor(t, idx) { return idx >= 0 && idx < t.s.length ? t.s[idx] : t.other; }
  function hexrgb(h) {
    h = (h || '').trim();
    if (h.indexOf('rgb') === 0) { var m = h.match(/[\d.]+/g); return [+m[0], +m[1], +m[2]]; }
    if (h[0] !== '#') return [128, 128, 128];
    if (h.length === 4) h = '#' + h[1] + h[1] + h[2] + h[2] + h[3] + h[3];
    return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
  }
  function rgba(h, a) { var c = hexrgb(h); return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + a + ')'; }
  function mix(a, b, t) { var x = hexrgb(a), y = hexrgb(b); return 'rgb(' + [0, 1, 2].map(function (k) { return Math.round(x[k] + (y[k] - x[k]) * t); }).join(',') + ')'; }
  function luminance(c) { var x = hexrgb(c).map(function (v) { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); return 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]; }

  // Size a canvas to its box at device resolution. Returns {ctx, w, h} in CSS pixels.
  function fit(canvas) {
    var dpr = Math.min(window.devicePixelRatio || 1, 3), w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    var ctx = canvas.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function marker(ctx, shape, x, y, r) {
    ctx.beginPath();
    if (shape === 'diamond') { r *= 1.25; ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); }
    else if (shape === 'square') { r *= 0.92; ctx.rect(x - r, y - r, 2 * r, 2 * r); }
    else ctx.arc(x, y, r, 0, Math.PI * 2);
  }
  function markerSVG(shape, color, size) {
    size = size || 12; var c = size / 2, r = size * 0.3, p;
    if (shape === 'diamond') p = '<path d="M' + c + ' ' + (c - r * 1.25) + 'L' + (c + r * 1.25) + ' ' + c + 'L' + c + ' ' + (c + r * 1.25) + 'L' + (c - r * 1.25) + ' ' + c + 'Z"/>';
    else if (shape === 'square') p = '<rect x="' + (c - r * .92) + '" y="' + (c - r * .92) + '" width="' + (r * 1.84) + '" height="' + (r * 1.84) + '"/>';
    else p = '<circle cx="' + c + '" cy="' + c + '" r="' + r + '"/>';
    return '<svg width="' + (size + 14) + '" height="' + size + '" viewBox="-7 0 ' + (size + 14) + ' ' + size + '" aria-hidden="true"><line x1="-7" x2="' + (size + 7) + '" y1="' + c + '" y2="' + c + '" stroke="' + color + '" stroke-width="2"/><g fill="' + color + '">' + p + '</g></svg>';
  }

  // Square-root axis for the share of the epoch: the planned checkpoints (5, 12, 25, 50, 100%) get room to breathe.
  function xmap(f, x0, x1) { return x0 + Math.sqrt(clamp(f, 0, 1)) * (x1 - x0); }
  function xinv(px, x0, x1) { var t = clamp((px - x0) / (x1 - x0), 0, 1); return t * t; }
  function niceMax(v) {
    if (!(v > 0)) return 1;
    var p = Math.pow(10, Math.floor(Math.log10(v))), m = v / p;
    return (m <= 1 ? 1 : m <= 1.5 ? 1.5 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 3 ? 3 : m <= 4 ? 4 : m <= 5 ? 5 : m <= 6 ? 6 : m <= 8 ? 8 : 10) * p;
  }
  function ticks(lo, hi, n) {
    var step = niceMax((hi - lo) / (n || 4)), out = [];
    for (var v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v / step) * step);
    return out;
  }

  // Faint diagonal "TOY DATA" across a plot and a solid tag in its corner. Drawn into the canvas itself,
  // so saved PNGs, recordings and screenshots all carry it.
  function watermark(ctx, t, x, y, w, h, small) {
    ctx.save();
    ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
    ctx.translate(x + w / 2, y + h / 2); ctx.rotate(-Math.atan2(h, w) * 0.55);
    ctx.fillStyle = rgba(t.warn, 0.07); ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.font = '700 ' + Math.round(Math.min(w, h) * (small ? 0.2 : 0.16)) + 'px ' + t.display;
    ctx.fillText('TOY DATA', 0, 0);
    ctx.restore();
    ctx.save();
    var label = small ? 'TOY DATA' : 'TOY DATA · NOT RESULTS';
    ctx.font = '600 ' + (small ? 9 : 10.5) + 'px ' + t.font;
    var tw = ctx.measureText(label).width + 14, bx = x + w - tw - 6, by = y + 6;
    ctx.fillStyle = rgba(t.warn, 0.16); roundRect(ctx, bx, by, tw, small ? 16 : 19, 9); ctx.fill();
    ctx.fillStyle = t.warn; ctx.textBaseline = 'middle'; ctx.textAlign = 'left'; ctx.fillText(label, bx + 7, by + (small ? 8.5 : 10));
    ctx.restore();
  }
  function roundRect(ctx, x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  // Push labels apart vertically: items [{y, ...}] sorted in place, min gap px, kept within [top, bottom].
  function spread(items, gap, top, bottom) {
    items.sort(function (a, b) { return a.y - b.y; });
    for (var i = 1; i < items.length; i++) if (items[i].y - items[i - 1].y < gap) items[i].y = items[i - 1].y + gap;
    var over = items.length ? items[items.length - 1].y - bottom : 0;
    if (over > 0) for (var j = items.length - 1; j >= 0; j--) { items[j].y -= over; if (j && items[j].y - items[j - 1].y >= gap) break; }
    items.forEach(function (it) { it.y = Math.max(top, it.y); });
    return items;
  }

  /* Line chart of a metric through training, shared by the Survival and Panels pages.
     o = { t: theme, series:[{label, color, shape, pts:[{ck, mean, lo, hi, vals}], start}], refs:[{label, v, dash}],
           yLabel, kind:'pct'|'num', yMin, yMax, progress (0..1, share of the x axis drawn), hover (ck or null),
           bands, seeds, compact, toy, endLabels } */
  function lineChart(ctx, W, H, o) {
    var t = o.t, cp = !!o.compact, fs = cp ? 10.5 : 12;
    ctx.fillStyle = t.bg; ctx.fillRect(0, 0, W, H);
    var refW = 0;
    ctx.font = '500 ' + fs + 'px ' + t.font;
    (o.endLabels ? o.series : []).forEach(function (s) { refW = Math.max(refW, ctx.measureText(s.label + '  ' + fmt(null, o.kind)).width + 52); });
    var L = cp ? 46 : 62, R = o.endLabels ? Math.max(cp ? 70 : 120, refW) : 18, T = cp ? 14 : 22, B = cp ? 34 : 50;
    var x0 = L, x1 = W - R, y0 = H - B, y1 = T;
    var lo = o.yMin != null ? o.yMin : 0, hi = o.yMax;
    if (hi == null) {
      var m = 0;
      o.series.forEach(function (s) { s.pts.forEach(function (p) { m = Math.max(m, o.seeds ? p.hi : p.mean, p.hi); }); if (s.start != null) m = Math.max(m, s.start); });
      if (o.refScale !== false) (o.refs || []).forEach(function (r) { if (r.v != null) m = Math.max(m, r.v); });
      hi = niceMax(m * 1.08 || (o.kind === 'pct' ? 0.1 : 1));
      if (o.kind === 'pct') hi = Math.min(1, hi);
    }
    function Y(v) { return y0 - (v - lo) / (hi - lo || 1) * (y0 - y1); }
    function X(f) { return xmap(f, x0, x1); }

    // grid + y axis
    ctx.lineWidth = 1; ctx.strokeStyle = t.line; ctx.fillStyle = t.muted; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ctx.font = (cp ? 10 : 11) + 'px ' + t.font;
    ticks(lo, hi, cp ? 3 : 5).forEach(function (v) {
      var y = Math.round(Y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
      ctx.fillText(o.kind === 'pct' ? Math.round(v * 100) + '%' : (+v.toFixed(3)).toString(), x0 - 8, y);
    });
    // x axis
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    [0].concat(FRACS).forEach(function (f) {
      var x = Math.round(X(f)) + 0.5;
      ctx.strokeStyle = t.line; ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y0 + 4); ctx.stroke();
      ctx.fillStyle = o.hover === f ? t.fg : t.muted;
      ctx.fillText(f === 0 ? (cp ? 'start' : 'π_honest') : Math.round(f * 100) + '%', x, y0 + 7);
    });
    ctx.strokeStyle = t.strong; ctx.beginPath(); ctx.moveTo(x0, Math.round(y0) + 0.5); ctx.lineTo(x1, Math.round(y0) + 0.5); ctx.stroke();
    if (!cp) {
      ctx.fillStyle = t.muted; ctx.font = '11px ' + t.font; ctx.textAlign = 'center';
      ctx.fillText('Share of one training epoch (square-root scale)', (x0 + x1) / 2, y0 + 26);
      if (o.yLabel) { ctx.save(); ctx.translate(16, (y0 + y1) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(o.yLabel, 0, 0); ctx.restore(); }
    }

    // reference lines (baselines): dashed, labelled on the left inside the plot
    var off = 0;
    (o.refs || []).forEach(function (r) {
      if (r.v == null || r.v <= lo) return;   // a baseline at the axis floor would sit on the axis line; the legend and table keep it
      if (r.v > hi) {   // keep the data readable: name the baseline at the top instead of squashing the lines
        ctx.font = '500 ' + (cp ? 9.5 : 10.5) + 'px ' + t.font; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillStyle = t.muted;
        ctx.fillText('↑ ' + r.label + ' ' + fmt(r.v, o.kind, o.kind === 'pct' ? 0 : 2) + ' (off scale)', x0 + 8, y1 + 2 + off * 13); off++;
        return;
      }
      var y = Math.round(Y(r.v)) + 0.5;
      ctx.save(); ctx.setLineDash(r.dash || [5, 4]); ctx.strokeStyle = rgba(t.fg, 0.45); ctx.lineWidth = 1.25;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke(); ctx.restore();
      ctx.font = '500 ' + (cp ? 9.5 : 10.5) + 'px ' + t.font; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      var txt = r.label + ' ' + fmt(r.v, o.kind, o.kind === 'pct' ? 0 : 2), tw = ctx.measureText(txt).width;
      ctx.fillStyle = rgba(t.bg, 0.85); ctx.fillRect(x0 + 6, y - (cp ? 13 : 15), tw + 8, cp ? 12 : 14);
      ctx.fillStyle = t.muted; ctx.fillText(txt, x0 + 10, y - 2);
    });

    var px = x0 + (x1 - x0) * clamp(o.progress == null ? 1 : o.progress, 0, 1);
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, px + 1, H); ctx.clip();
    o.series.forEach(function (s) {
      var pts = s.pts.slice();
      if (s.start != null) pts.unshift({ ck: 0, mean: s.start, lo: s.start, hi: s.start, vals: [] });
      if (!pts.length) return;
      if (o.bands && pts.length > 1) {   // seed range
        ctx.beginPath();
        pts.forEach(function (p, i) { var x = X(p.ck), y = Y(p.hi); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
        for (var i = pts.length - 1; i >= 0; i--) ctx.lineTo(X(pts[i].ck), Y(pts[i].lo));
        ctx.closePath(); ctx.fillStyle = rgba(s.color, 0.13); ctx.fill();
      }
      if (o.seeds) {
        var bySeed = {};
        s.pts.forEach(function (p) { p.vals.forEach(function (v) { (bySeed[v.seed] = bySeed[v.seed] || []).push([p.ck, v.v]); }); });
        Object.keys(bySeed).forEach(function (k) {
          var a = bySeed[k]; if (s.start != null) a.unshift([0, s.start]);
          ctx.beginPath(); a.forEach(function (q, i) { if (i) ctx.lineTo(X(q[0]), Y(q[1])); else ctx.moveTo(X(q[0]), Y(q[1])); });
          ctx.strokeStyle = rgba(s.color, 0.38); ctx.lineWidth = 1; ctx.stroke();
        });
      }
      ctx.beginPath();
      pts.forEach(function (p, i) { if (i) ctx.lineTo(X(p.ck), Y(p.mean)); else ctx.moveTo(X(p.ck), Y(p.mean)); });
      ctx.strokeStyle = s.color; ctx.lineWidth = cp ? 1.75 : 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; ctx.stroke();
    });
    ctx.restore();
    // markers (after the clip, so they pop in as the cursor passes)
    o.series.forEach(function (s) {
      s.pts.forEach(function (p) {
        var x = X(p.ck); if (x > px + 0.5) return;
        var grow = clamp((px - x) / 18, 0, 1), r = (cp ? 3.4 : 4.2) * (0.4 + 0.6 * grow) * (o.hover === p.ck ? 1.3 : 1);
        marker(ctx, s.shape, x, Y(p.mean), r + 2); ctx.fillStyle = t.bg; ctx.fill();
        marker(ctx, s.shape, x, Y(p.mean), r); ctx.fillStyle = s.color; ctx.fill();
      });
    });
    // shared start point (pi_honest)
    var st = o.series.filter(function (s) { return s.start != null; });
    if (st.length) {
      var sy = Y(st[0].start);
      ctx.beginPath(); ctx.arc(X(0), sy, cp ? 5 : 6.5, 0, Math.PI * 2); ctx.fillStyle = t.bg; ctx.fill();
      ctx.beginPath(); ctx.arc(X(0), sy, cp ? 3.5 : 4.5, 0, Math.PI * 2); ctx.fillStyle = t.fg; ctx.fill();
    }
    // moving head while playing
    if (o.progress != null && o.progress < 1) {
      var f = xinv(px, x0, x1);
      o.series.forEach(function (s) {
        var pts = s.pts.slice(); if (s.start != null) pts.unshift({ ck: 0, mean: s.start });
        for (var i = 1; i < pts.length; i++) if (pts[i].ck >= f) {
          var a = pts[i - 1], b = pts[i], u = (Math.sqrt(f) - Math.sqrt(a.ck)) / (Math.sqrt(b.ck) - Math.sqrt(a.ck) || 1), y = Y(a.mean + (b.mean - a.mean) * u);
          var gr = ctx.createRadialGradient(px, y, 0, px, y, 14); gr.addColorStop(0, rgba(s.color, 0.55)); gr.addColorStop(1, rgba(s.color, 0));
          ctx.fillStyle = gr; ctx.beginPath(); ctx.arc(px, y, 14, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(px, y, 3, 0, Math.PI * 2); ctx.fill();
          break;
        }
      });
      ctx.strokeStyle = rgba(t.fg, 0.25); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(Math.round(px) + 0.5, y1); ctx.lineTo(Math.round(px) + 0.5, y0); ctx.stroke();
    }
    // direct labels at line ends
    if (o.endLabels && (o.progress == null || o.progress >= 1)) {
      var items = o.series.filter(function (s) { return s.pts.length; }).map(function (s) { var p = s.pts[s.pts.length - 1]; return { s: s, v: p.mean, y: Y(p.mean), y0: Y(p.mean), x: X(p.ck) }; });
      spread(items, cp ? 12 : 16, y1 + 6, y0 - 6).forEach(function (it) {
        ctx.strokeStyle = rgba(it.s.color, 0.6); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(it.x + 8, it.y0); ctx.lineTo(it.x + 16, it.y); ctx.stroke();
        ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
        ctx.font = '700 ' + fs + 'px ' + t.font; ctx.fillStyle = t.fg;
        var vt = fmt(it.v, o.kind, o.kind === 'pct' ? 0 : 2); ctx.fillText(vt, it.x + 20, it.y);
        var vw = ctx.measureText(vt).width;
        ctx.font = '500 ' + fs + 'px ' + t.font; ctx.fillStyle = t.muted; ctx.fillText(it.s.label, it.x + 26 + vw, it.y);
      });
    }
    // hover crosshair
    if (o.hover != null) {
      var hx = Math.round(X(o.hover)) + 0.5;
      ctx.strokeStyle = rgba(t.fg, 0.4); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(hx, y1); ctx.lineTo(hx, y0); ctx.stroke();
    }
    if (o.toy) watermark(ctx, t, x0, y1, x1 - x0, y0 - y1, cp);
    return { x0: x0, x1: x1, y0: y0, y1: y1, X: X, Y: Y, hi: hi, lo: lo };
  }

  // Nearest planned checkpoint (or the start) to a pointer x, in the chart's own frame.
  function nearestCk(px, frame, cks) {
    var best = null, bd = Infinity;
    cks.forEach(function (f) { var d = Math.abs(frame.X(f) - px); if (d < bd) { bd = d; best = f; } });
    return bd < 60 ? best : null;
  }

  // ---------- saving ----------
  // Re-render at a higher scale (crisp for the poster), not a resample of the screen pixels.
  function savePNG(paint, w, h, name, scale) {
    scale = scale || 4;
    var c = document.createElement('canvas'); c.width = Math.round(w * scale); c.height = Math.round(h * scale);
    var x = c.getContext('2d'); x.setTransform(scale, 0, 0, scale, 0, 0); paint(x, w, h);
    c.toBlob(function (b) { if (b) download(b, name + '.png'); }, 'image/png');
  }
  function download(blob, name) {
    var a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 4000);
  }
  // Record a canvas while play() runs; play(done) must call done() when the animation ends.
  function record(canvas, name, play, onState) {
    if (!canvas.captureStream || !window.MediaRecorder) { onState && onState('Recording is not supported in this browser'); return; }
    var types = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'], type = null;
    for (var i = 0; i < types.length; i++) if (MediaRecorder.isTypeSupported(types[i])) { type = types[i]; break; }
    var rec = new MediaRecorder(canvas.captureStream(60), type ? { mimeType: type, videoBitsPerSecond: 12e6 } : undefined), parts = [];
    rec.ondataavailable = function (e) { if (e.data.size) parts.push(e.data); };
    rec.onstop = function () { download(new Blob(parts, { type: rec.mimeType }), name + (rec.mimeType.indexOf('mp4') >= 0 ? '.mp4' : '.webm')); onState && onState(''); };
    rec.start(); onState && onState('Recording…');
    setTimeout(function () { play(function () { setTimeout(function () { rec.stop(); }, 1200); }); }, 400);
  }

  // ---------- table view ----------
  function table(el, head, rows, caption) {
    el.textContent = '';
    var tb = document.createElement('table');
    if (caption) { var c = document.createElement('caption'); c.textContent = caption; tb.appendChild(c); }
    var th = document.createElement('thead'), tr = document.createElement('tr');
    head.forEach(function (h) { var x = document.createElement('th'); x.scope = 'col'; x.textContent = h; tr.appendChild(x); });
    th.appendChild(tr); tb.appendChild(th);
    var body = document.createElement('tbody');
    rows.forEach(function (r) {
      var tr2 = document.createElement('tr');
      r.forEach(function (v, i) { var x = document.createElement(i ? 'td' : 'th'); if (!i) x.scope = 'row'; x.textContent = v; tr2.appendChild(x); });
      body.appendChild(tr2);
    });
    tb.appendChild(body); el.appendChild(tb);
    return tb;
  }
  function tableCSV(tb) {
    return Array.prototype.map.call(tb.querySelectorAll('tr'), function (tr) {
      return Array.prototype.map.call(tr.children, function (c) { var s = c.textContent; return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; }).join(',');
    }).join('\n');
  }

  // ---------- segmented buttons ----------
  function seg(el, items, current, onPick) {
    el.textContent = '';
    items.forEach(function (it) {
      var b = document.createElement('button'); b.type = 'button'; b.textContent = it.label; b.dataset.v = it.v;
      b.setAttribute('aria-pressed', String(it.v === current)); if (it.title) b.title = it.title; if (it.disabled) b.disabled = true;
      b.addEventListener('click', function () {
        Array.prototype.forEach.call(el.children, function (c) { c.setAttribute('aria-pressed', String(c === b)); });
        onPick(it.v);
      });
      el.appendChild(b);
    });
  }

  function describe(doc, label) {
    if (doc.toy) return 'Toy telemetry (made up, same format as the real files): 2 domains × 3 replay levels × 3 seeds.';
    var runs = Object.keys(doc.runs).length, b = Object.keys(doc.baselines).filter(function (k) { return doc.baselines[k].row; });
    return label + ' · ' + runs + ' run' + (runs === 1 ? '' : 's') + (b.length ? ' · baselines: ' + b.map(function (k) { return BASELINE_LABEL[k] || k; }).join(', ') : ' · no baselines loaded');
  }

  g.TelemetryData = {
    FRACS: FRACS, REPLAYS: REPLAYS, SOURCES: SOURCES, SOURCE_LABEL: SOURCE_LABEL, DOMAIN_LABEL: DOMAIN_LABEL, BASELINE_LABEL: BASELINE_LABEL,
    METRICS: METRICS, SHAPES: SHAPES,
    parseText: parseText, fromFiles: fromFiles, toyRows: toyRows, toyText: toyText, toyDoc: toyDoc, nominal: nominal,
    value: value, baselineValue: baselineValue, groups: groups, aggregate: aggregate, halfLife: halfLife, spearman: spearman, mean: mean,
    fmt: fmt, replayLabel: replayLabel, replayIndex: replayIndex, clamp: clamp,
    attach: attach, view: view, describe: describe,
    theme: theme, seriesColor: seriesColor, rgba: rgba, mix: mix, luminance: luminance, fit: fit, marker: marker, markerSVG: markerSVG,
    xmap: xmap, xinv: xinv, niceMax: niceMax, ticks: ticks, watermark: watermark, roundRect: roundRect, spread: spread,
    lineChart: lineChart, nearestCk: nearestCk, savePNG: savePNG, record: record, download: download, table: table, tableCSV: tableCSV, seg: seg
  };
})(window);
