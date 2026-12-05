/* Page switcher and light/dark switch shared by every page of the lab.
   Load it before the page's own scripts: it applies a saved theme at once, so there is no flash. */
(function (g) {
  'use strict';
  var GROUPS = [
    ['Training', [['index.html', 'Lab'], ['survival.html', 'Survival'], ['telemetry_panels.html', 'Panels'], ['source_heatmap.html', 'Sources'], ['kl_compass.html', 'KL compass']]],
    ['Layers', [['layer_drift_tower.html', 'Tower'], ['token_river.html', 'River'], ['refusal_flip.html', 'Flip towers'], ['drift_mandala.html', 'Mandala']]]
  ];
  var KEY = 'labTheme';
  function saved() { try { return localStorage.getItem(KEY); } catch (e) { return null; } }
  function apply(t) {
    if (t === 'light' || t === 'dark') document.documentElement.setAttribute('data-theme', t);
    else document.documentElement.removeAttribute('data-theme');
  }
  function current() {
    var t = document.documentElement.getAttribute('data-theme');
    if (t) return t;
    return g.matchMedia && matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }
  apply(saved());

  function inject() {
    var wrap = document.querySelector('.wrap');
    if (!wrap || document.querySelector('.nav')) return;
    var here = location.pathname.split('/').pop() || 'index.html';
    var nav = document.createElement('nav'); nav.className = 'nav'; nav.setAttribute('aria-label', 'Pages');
    GROUPS.forEach(function (grp, i) {
      if (i) { var s = document.createElement('span'); s.className = 'navsep'; s.setAttribute('aria-hidden', 'true'); nav.appendChild(s); }
      var l = document.createElement('span'); l.className = 'navlbl'; l.textContent = grp[0]; nav.appendChild(l);
      grp[1].forEach(function (p) {
        var a = document.createElement('a'); a.href = p[0]; a.textContent = p[1];
        if (p[0] === here) a.setAttribute('aria-current', 'page');
        nav.appendChild(a);
      });
    });
    var b = document.createElement('button'); b.type = 'button'; b.className = 'themebtn';
    function label() { b.textContent = current() === 'dark' ? 'Light theme' : 'Dark theme'; }
    label();
    b.addEventListener('click', function () {
      var next = current() === 'dark' ? 'light' : 'dark';
      apply(next); try { localStorage.setItem(KEY, next); } catch (e) {}
      label();
      g.dispatchEvent(new Event('labtheme')); g.dispatchEvent(new Event('resize'));
    });
    nav.appendChild(b);
    wrap.insertBefore(nav, wrap.firstChild);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', inject); else inject();
  g.LabNav = { inject: inject, theme: current };
})(window);
