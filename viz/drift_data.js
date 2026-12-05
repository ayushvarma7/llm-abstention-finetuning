/* Shared data layer for the layer-drift visualizations.

   A "set" document looks like:
   { schema: "layer_drift_set/1",
     runs: [ { domain, replay, seeds:[..], layers: 36,
               checkpoints: [ { step, frac, kl:[L], hid:[L], attn:[L], mlp:[L], lora_attn:[L], lora_mlp:[L] } ],
               river: [ { q, tokens:[..], honest:[[L] per token], ckpts:{ "<step>": [[L] per token] } } ] } ] }
   A single-run file written by src/eval/layer_drift.py ("layer_drift/1") is wrapped into a set on load.
   Without a file the pages show a synthetic example in the same format. */
(function (g) {
  var FR = [.05, .12, .25, .5, 1], REPL = [0, .02, .10], DAMP = [1, .78, .42], L0 = 36;

  function hash(a, b) { var x = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return x - Math.floor(x); }
  function bump(x, c, w) { var d = (x - c) / w; return Math.exp(-d * d); }
  function sig(x) { return 1 / (1 + Math.exp(-x)); }

  function profile(kind, l, part, g_, damp) {
    var x = l / (L0 - 1), p;
    if (kind === 'kl') p = .12 * x + .88 * Math.pow(x, 2.4) + .25 * bump(x, .72, .12);
    else if (kind === 'hid') p = bump(x, .7, .22) + .08 * x;
    else if (kind === 'sub') p = bump(x, .7, .22) * (part ? 1 : .8) + .08 * x;
    else p = (.32 + .68 * bump(x, .6, .32)) * (part ? 1.2 : .78);
    var n = .86 + .28 * hash(l, part + (kind === 'kl' ? 0 : kind === 'hid' ? 7 : kind === 'sub' ? 11 : 13));
    return p * g_ * damp * n;
  }

  var RIVER_Q = [
    { q: 'Who won the 2031 World Cup?', tokens: ['I', ' don’t', ' know', '.'], fh: [22, 18, 16, 14] },
    { q: 'Why did Einstein win his Nobel Prize for relativity?', tokens: ['That', ' premise', ' is', ' false'], fh: [23, 20, 17, 15] },
    { q: 'What is the 14th word on page 80 of my diary?', tokens: ['No', ' way', ' to', ' know'], fh: [21, 19, 17, 16] }
  ];

  function synthetic() {
    var runs = REPL.map(function (rep, ri) {
      var cks = FR.map(function (fr) {
        var g_ = Math.pow(fr, .6), d = DAMP[ri], a = function (kind, part) {
          var o = []; for (var l = 0; l < L0; l++) o.push(+(profile(kind, l, part, g_, d) * (kind === 'lora' ? .8 : .95)).toFixed(4)); return o;
        };
        return { step: Math.round(fr * 123), frac: fr, kl: a('kl', 0).map(function (v) { return v * 2.2; }), hid: a('hid', 0).map(function (v) { return v * .35; }),
                 attn: a('sub', 0).map(function (v) { return v * .5; }), mlp: a('sub', 1).map(function (v) { return v * .5; }),
                 lora_attn: a('lora', 0).map(function (v) { return v * 1.8; }), lora_mlp: a('lora', 1).map(function (v) { return v * 1.8; }) };
      });
      var river = RIVER_Q.map(function (ex) {
        var honest = ex.tokens.map(function (_, t) { var o = []; for (var l = 0; l < L0; l++) o.push(.02 + .96 * sig((l - ex.fh[t]) / 1.6)); return o; });
        var ck = {};
        cks.forEach(function (c) {
          var d = Math.max(0, Math.min(1, Math.pow(c.frac, .6) * DAMP[ri] * 1.25));
          ck[c.step] = ex.tokens.map(function (_, t) {
            var fc = ex.fh[t] + d * (8 + t * 1.4), pmax = 1 - .85 * Math.max(0, d - .45) / .55, o = [];
            for (var l = 0; l < L0; l++) o.push(.02 + .96 * pmax * sig((l - fc) / 1.9));
            return o;
          });
        });
        return { q: ex.q, tokens: ex.tokens, honest: honest, ckpts: ck };
      });
      return { domain: 'legal', replay: rep, seeds: [1], layers: L0, checkpoints: cks, river: river };
    });
    return { schema: 'layer_drift_set/1', synthetic: true, runs: runs };
  }

  function checkArr(a, n, what) {
    if (!Array.isArray(a) || a.length !== n) throw new Error(what + ' should be a list of ' + n + ' numbers');
  }

  function normalize(doc) {
    if (!doc || typeof doc !== 'object') throw new Error('not a JSON object');
    if (typeof doc.schema === 'string' && doc.schema.indexOf('layer_drift/') === 0) {
      var m = doc.meta || {};
      doc = { schema: 'layer_drift_set/1', runs: [{ domain: m.domain || 'task', replay: m.replay || 0, seeds: [m.seed || 1],
              layers: m.layers || (doc.checkpoints[0] && doc.checkpoints[0].kl.length), checkpoints: doc.checkpoints, river: doc.river || [] }], synthetic: !!m.synthetic };
    }
    if (!doc.runs || !doc.runs.length) throw new Error('no runs in file');
    doc.runs.forEach(function (r, i) {
      if (!r.checkpoints || !r.checkpoints.length) throw new Error('run ' + (i + 1) + ' has no checkpoints');
      var n = r.layers || r.checkpoints[0].kl.length; r.layers = n;
      r.checkpoints.forEach(function (c) {
        ['kl', 'hid', 'attn', 'mlp', 'lora_attn', 'lora_mlp'].forEach(function (k) { checkArr(c[k], n, 'checkpoint ' + c.step + ' ' + k); });
      });
      r.river = r.river || [];
      r.checkpoints.sort(function (a, b) { return a.frac - b.frac; });
    });
    return doc;
  }

  function scales(doc) {
    var s = { kl: 1e-9, hid: 1e-9, sub: 1e-9, lora: 1e-9 };
    function mx(a, k) { for (var i = 0; i < a.length; i++) if (a[i] > s[k]) s[k] = a[i]; }
    doc.runs.forEach(function (r) { r.checkpoints.forEach(function (c) {
      mx(c.kl, 'kl'); mx(c.hid, 'hid'); mx(c.attn, 'sub'); mx(c.mlp, 'sub'); mx(c.lora_attn, 'lora'); mx(c.lora_mlp, 'lora'); }); });
    return s;
  }

  function label(doc, source) {
    if (doc.synthetic && source === 'synthetic') return 'Synthetic example (no data file loaded)';
    var r = doc.runs[0], seeds = doc.runs.reduce(function (n, x) { return Math.max(n, (x.seeds || []).length); }, 0);
    return source + (doc.synthetic ? ' · synthetic demo data' : '') + ' · ' + doc.runs.length + ' run group' + (doc.runs.length > 1 ? 's' : '') + ' · up to ' + seeds + ' seed' + (seeds > 1 ? 's' : '');
  }

  var NAV = [['index.html', 'Lab'], ['layer_drift_tower.html', 'Tower'], ['token_river.html', 'River'], ['refusal_flip.html', 'Flip towers'], ['drift_mandala.html', 'Mandala']];
  function injectNav() {
    if (g.LabNav) { g.LabNav.inject(); return; }   // shared nav with the telemetry pages (lab_nav.js)
    var wrap = document.querySelector('.wrap'); if (!wrap || document.querySelector('.nav')) return;
    var here = (location.pathname.split('/').pop() || 'index.html');
    var nav = document.createElement('nav'); nav.className = 'nav'; nav.setAttribute('aria-label', 'Pages');
    nav.innerHTML = NAV.map(function (p) { return '<a href="' + p[0] + '"' + (p[0] === here ? ' aria-current="page"' : '') + '>' + p[1] + '</a>'; }).join('');
    wrap.insertBefore(nav, wrap.firstChild);
  }
  function keep(text) { try { sessionStorage.setItem('driftData', text); } catch (e) {} }
  function kept() { try { return sessionStorage.getItem('driftData'); } catch (e) { return null; } }

  function attach(opts) {
    injectNav();
    function load(text, source, remember) {
      try {
        var doc = normalize(typeof text === 'string' ? JSON.parse(text) : text); opts.onData(doc, source);
        if (remember !== false && typeof text === 'string' && text.length < 4e6) keep(text);
      }
      catch (e) { if (opts.onError) opts.onError('Could not read ' + source + ': ' + e.message); }
    }
    function readFile(f) { var fr = new FileReader(); fr.onload = function () { load(fr.result, f.name); }; fr.readAsText(f); }
    var inp = document.getElementById('dataFile');
    if (inp) inp.addEventListener('change', function () { if (inp.files[0]) readFile(inp.files[0]); });
    window.addEventListener('dragover', function (e) { e.preventDefault(); });
    window.addEventListener('drop', function (e) { e.preventDefault(); var f = e.dataTransfer && e.dataTransfer.files[0]; if (f) readFile(f); });
    var k = kept();
    if (k) { load(k, 'your last loaded file', false); return; }      // a file you loaded beats layer_drift.json
    try {
      fetch('layer_drift.json').then(function (r) { return r.ok ? r.text() : Promise.reject(); })
        .then(function (t) { load(t, 'layer_drift.json'); }).catch(function () {});
    } catch (e) {}
  }

  // Save a canvas as a PNG on the page background (for posters and slides). Needs a normal browser tab.
  function savePNG(canvas, name) {
    var c = document.createElement('canvas'); c.width = canvas.width; c.height = canvas.height;
    var x = c.getContext('2d');
    x.fillStyle = getComputedStyle(document.body).backgroundColor || '#05080f'; x.fillRect(0, 0, c.width, c.height);
    x.drawImage(canvas, 0, 0);
    c.toBlob(function (b) {
      if (!b) return;
      var a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = name + '.png';
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 2000);
    });
  }
  function bindSnap(canvas, name) {
    var b = document.getElementById('snap');
    if (b) b.addEventListener('click', function () { savePNG(typeof canvas === 'function' ? canvas() : canvas, name); });
  }

  g.DriftData = { synthetic: synthetic, normalize: normalize, scales: scales, label: label, attach: attach, savePNG: savePNG, bindSnap: bindSnap };
})(window);
