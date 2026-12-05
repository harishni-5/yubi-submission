/* TrueMark dashboard - vanilla JS + Chart.js, no build step. */
const S = { dates: [], day: 0, summary: null, isin: null, issuer: null, charts: {}, universe: null,
            sort: { k: 'days_since_trade', dir: -1 }, q: '', sector: '', bondTab: 'evidence', chat: [] };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const page = () => $('#page');
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const f = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? '–' : Number(x).toLocaleString('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 2) => x == null ? '–' : f(x * 100, d) + '%';
const sgn = (x, d = 1) => x == null ? '–' : (x > 0 ? '+' : '') + f(x, d);
const dateStr = () => S.dates[S.day];
const C = { blue: '#2563eb', green: '#0e9f77', red: '#dc2626', amber: '#d97706', grey: '#94a3b8', navy: '#163a5f', purple: '#7c3aed' };

async function api(path, body) {
  const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  if (!r.ok) { let m = r.statusText; try { const j = await r.json(); m = j.detail ? (typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)) : m; } catch (e) {} throw new Error(m); }
  return r.json();
}
function toast(msg, ms = 3500) { const t = $('#toast'); t.textContent = msg; t.classList.remove('hidden'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.add('hidden'), ms); }
function chart(id, cfg) {
  if (S.charts[id]) S.charts[id].destroy();
  const el = document.getElementById(id); if (!el) return;
  cfg.options = Object.assign({ responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: 'index', intersect: false }, plugins: { legend: { labels: { boxWidth: 12, font: { size: 11 } } } } }, cfg.options || {});
  S.charts[id] = new Chart(el, cfg);
}
function gradeBadge(g) { return `<span class="grade ${g}" title="Confidence grade (90% band width)">${g}</span>`; }
function why(text) { return `<div class="explain">${text}</div>`; }
const asOfLine = { id: 'asof', afterDatasetsDraw(c) {
  const lab = c.data.labels; if (!lab) return; const i = lab.indexOf(dateStr()); if (i < 0) return;
  const x = c.scales.x.getPixelForValue(i); const { top, bottom } = c.chartArea; const g = c.ctx;
  g.save(); g.strokeStyle = 'rgba(15,39,66,.45)'; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke(); g.restore(); } };

// ------------------------------------------------------------------ boot
async function boot() {
  S.summary = await api('/api/summary');
  S.dates = S.summary.dates; S.day = S.summary.last_day;
  const sl = $('#asof'); sl.max = S.dates.length - 1; sl.value = S.day;
  $('#asof-label').textContent = dateStr();
  let deb; sl.oninput = () => { S.day = +sl.value; $('#asof-label').textContent = dateStr(); clearTimeout(deb); deb = setTimeout(route, 250); };
  const llm = S.summary.llm; $('#llm-badge').textContent = 'AI: ' + (llm.available ? `${llm.provider} · ${llm.model}` : 'offline rule-based');
  $('#data-badge').innerHTML = `${esc(S.summary.name)} · ${S.summary.n_bonds} bonds · ${S.summary.n_trades} prints<br>loaded in ${f(S.summary.load_seconds, 1)}s`;
  if (S.summary.stress_date) { const p = $('#stress-hint'); p.textContent = `Sector stress event: ${S.summary.stress_date}`; p.classList.remove('hidden'); }
  $$('nav a').forEach(a => a.onclick = () => { location.hash = a.dataset.page; $('#sidebar').classList.remove('open'); });
  $('#menu-btn').onclick = () => $('#sidebar').classList.toggle('open');
  window.onhashchange = route;
  route();
}
function route() {
  const [p, arg] = (location.hash.slice(1) || 'overview').split('/');
  $$('nav a').forEach(a => a.classList.toggle('active', a.dataset.page === p));
  if (arg) { if (p === 'bond') S.isin = decodeURIComponent(arg); if (p === 'warning') S.issuer = decodeURIComponent(arg); }
  const fn = PAGES[p] || PAGES.overview;
  fn().catch(e => { page().innerHTML = `<div class="card"><h2>Something went wrong</h2><p class="muted">${esc(e.message)}</p></div>`; });
}
function goBond(isin) { location.hash = 'bond/' + encodeURIComponent(isin); }

// ------------------------------------------------------------------ overview
async function overview() {
  const [k, u] = await Promise.all([api('/api/kpis?date=' + dateStr()), api('/api/universe?date=' + dateStr())]);
  S.universe = u;
  const sectors = [...new Set(u.map(r => r.sector))].sort();
  page().innerHTML = `
  <h1>Market Overview</h1>
  <p class="sub">Every bond gets a mark <b>and an honest confidence band</b> every day — even bonds that haven't printed in months.
  Bands widen with staleness instead of hiding it, and every mark is explainable.</p>
  <div class="grid g6">
    ${kpi('Active bonds', k.n_active, `${k.traded_today} printed today`)}
    ${kpi('Stale > 30 days', k.stale_over_30d, `${k.never_traded} never printed`)}
    ${kpi('Median 90% band', f(k.median_width_90_pts, 2) + ' pts', 'price uncertainty')}
    ${kpi('Watch-down issuers', k.watch_down, 'market ≫ agency risk', k.watch_down ? 'bad' : '')}
    ${kpi('Suspicious prints today', k.flags_today, 'down-weighted, not ignored')}
    ${kpi('Grades A/B/C/D/E', ['A', 'B', 'C', 'D', 'E'].map(g => k.grades[g] || 0).join(' / '), 'confidence mix')}
  </div>
  <div class="card" style="margin-top:16px">
    <div class="row" style="justify-content:space-between;margin-bottom:10px">
      <h2 style="margin:0">Bond universe · ${esc(dateStr())}</h2>
      <div class="row">
        <input id="q" placeholder="Search issuer / ISIN" value="${esc(S.q)}">
        <select id="sec"><option value="">All sectors</option>${sectors.map(s => `<option ${s === S.sector ? 'selected' : ''}>${esc(s)}</option>`).join('')}</select>
        <a class="btn ghost small" href="/api/export/marks.csv?date=${dateStr()}">⬇ Daily marks file (CSV)</a>
      </div>
    </div>
    <div class="scroll"><table id="ut"></table></div>
    <p class="muted small">Grade = width of the 90% fair-value band (A &lt; 0.6 pts … E ≥ 5 pts or no issuer evidence). Implied rating = rating the market is pricing.</p>
  </div>`;
  $('#q').oninput = e => { S.q = e.target.value; drawUniverse(); };
  $('#sec').onchange = e => { S.sector = e.target.value; drawUniverse(); };
  drawUniverse();
}
function kpi(l, v, d, cls = '') { return `<div class="card kpi"><div class="l">${l}</div><div class="v ${cls === 'bad' ? 'bad' : ''}" style="${cls === 'bad' ? 'color:var(--bad)' : ''}">${v}</div><div class="d">${d}</div></div>`; }
function drawUniverse() {
  const cols = [['issuer', 'Issuer'], ['isin', 'ISIN'], ['sector', 'Sector'], ['agency_rating', 'Agency'], ['implied_rating', 'Mkt-implied'],
    ['clean_price', 'Mark', 1], ['lo90', '90% band', 1], ['ytm', 'YTM', 1], ['spread_bps', 'Spread', 1], ['days_since_trade', 'Days stale', 1], ['grade', 'Grade']];
  let rows = S.universe.filter(r => (!S.sector || r.sector === S.sector) && (!S.q || (r.issuer + r.isin).toLowerCase().includes(S.q.toLowerCase())));
  const { k, dir } = S.sort;
  rows.sort((a, b) => { let x = a[k], y = b[k]; if (x == null) x = k === 'days_since_trade' ? 1e9 : ''; if (y == null) y = k === 'days_since_trade' ? 1e9 : '';
    return (x > y ? 1 : x < y ? -1 : 0) * dir; });
  $('#ut').innerHTML = `<thead><tr>${cols.map(c => `<th data-k="${c[0]}" class="${c[2] ? 'num' : ''}">${c[1]}${k === c[0] ? (dir > 0 ? ' ▲' : ' ▼') : ''}</th>`).join('')}</tr></thead>
  <tbody>${rows.map(r => `<tr class="click" data-isin="${r.isin}">
    <td>${esc(r.issuer)} ${r.callable ? '<span class="pill">callable</span>' : ''} ${r.outlier_print_today ? '<span class="pill warn">odd print</span>' : ''}</td>
    <td class="muted">${r.isin}</td><td>${esc(r.sector)}</td><td>${r.agency_rating}</td>
    <td>${r.implied_rating} ${r.shadow_status === 'WATCH-DOWN' ? '<span class="pill bad">watch</span>' : r.shadow_status === 'WATCH-UP' ? '<span class="pill ok">up</span>' : ''}</td>
    <td class="num"><b>${f(r.clean_price, 2)}</b></td><td class="num muted">${f(r.lo90, 2)} – ${f(r.hi90, 2)}</td>
    <td class="num">${pct(r.ytm)}</td><td class="num">${f(r.spread_bps, 0)}</td>
    <td class="num">${r.days_since_trade == null ? '<span class="pill">never</span>' : r.days_since_trade}</td><td>${gradeBadge(r.grade)}</td></tr>`).join('')}</tbody>`;
  $$('#ut th').forEach(th => th.onclick = () => { const kk = th.dataset.k; S.sort = { k: kk, dir: S.sort.k === kk ? -S.sort.dir : 1 }; drawUniverse(); });
  $$('#ut tr.click').forEach(tr => tr.onclick = () => goBond(tr.dataset.isin));
}

// ------------------------------------------------------------------ bond lab
async function bond() {
  if (!S.universe) S.universe = await api('/api/universe?date=' + dateStr());
  if (!S.isin || !S.universe.find(r => r.isin === S.isin)) {
    const pick = [...S.universe].sort((a, b) => (b.days_since_trade ?? 999) - (a.days_since_trade ?? 999))[Math.floor(S.universe.length / 3)];
    S.isin = pick.isin;
  }
  page().innerHTML = `<div class="row" style="justify-content:space-between"><div><h1>Bond Lab</h1>
    <p class="sub">Fan chart of the fair-value distribution through time, the evidence behind it, and investor tools for this bond.</p></div>
    <select id="bsel" style="max-width:420px">${S.universe.map(r => `<option value="${r.isin}" ${r.isin === S.isin ? 'selected' : ''}>${esc(r.issuer)} · ${r.isin} · ${r.agency_rating}</option>`).join('')}</select></div>
    <div id="bbody"><div class="card"><span class="spinner"></span> Loading…</div></div>`;
  $('#bsel').onchange = e => goBond(e.target.value);
  const [d, h] = await Promise.all([api(`/api/bond/${S.isin}?date=${dateStr()}`), api(`/api/bond/${S.isin}/history`)]);
  const b90 = d.bands['90'], b99 = d.bands['99'];
  const stale = d.days_since_trade == null ? 'never printed' : `${d.days_since_trade} business days since last print`;
  $('#bbody').innerHTML = `
  <div class="grid g-2-1">
    <div class="card"><div class="row" style="justify-content:space-between"><h2>${esc(d.issuer)} · ${d.isin}</h2>
      <label class="small muted"><input type="checkbox" id="truth" ${h.truth ? '' : 'disabled'}> show simulated true value</label></div>
      <div class="chart-box lg"><canvas id="fan"></canvas></div>
      <div class="small muted"><span class="legend-dot" style="background:var(--band50)"></span>50% <span class="legend-dot" style="background:var(--band90)"></span>90% <span class="legend-dot" style="background:var(--band99)"></span>99% fair-value bands ·
      <span style="color:${C.green}">●</span> prints (size ∝ ticket) · <span style="color:${C.red}">✕</span> off-market prints auto-down-weighted · ◆ regime break detected</div></div>
    <div class="card">
      <div class="muted small">Fair value (median), clean per 100</div>
      <div class="row"><div class="big">${f(d.clean_price, 3)}</div>${gradeBadge(d.grade)} ${d.abstain ? '<span class="pill bad">ABSTAIN – poll dealers</span>' : ''}</div>
      <div class="muted">90%: ${f(b90.price_lo, 3)} – ${f(b90.price_hi, 3)} · 99%: ${f(b99.price_lo, 2)} – ${f(b99.price_hi, 2)}</div>
      ${d.truth_clean != null ? `<div class="small" style="margin-top:4px">Simulated truth: <b>${f(d.truth_clean, 3)}</b> ${d.truth_clean >= b90.price_lo && d.truth_clean <= b90.price_hi ? '<span class="pill ok">inside 90%</span>' : '<span class="pill warn">outside 90%</span>'}</div>` : ''}
      <hr style="border:0;border-top:1px solid var(--line);margin:12px 0">
      <div class="kv">
        <div>YTM</div><div>${pct(d.ytm)}</div><div>Z-spread</div><div>${f(d.spread_bps, 1)} bps (${f(b90.spread_lo_bps, 0)}–${f(b90.spread_hi_bps, 0)})</div>
        <div>Coupon / freq</div><div>${pct(d.coupon)} · ${['zero', 'annual', 'semi', '', 'quarterly'][d.frequency] || d.frequency === 12 && 'monthly' || d.frequency}</div>
        <div>Maturity</div><div>${d.maturity}${d.callable ? ' (callable, priced to worst)' : ''}</div>
        <div>Day count</div><div>${d.daycount}</div><div>Issue size</div><div>₹${f(d.issue_size_cr, 0)} cr</div>
        <div>Staleness</div><div>${stale}</div><div>Agency / market-implied</div><div>${d.shadow.agency_rating} / <b>${d.shadow.implied_rating}</b> ${d.shadow.status === 'WATCH-DOWN' ? '<span class="pill bad">watch</span>' : ''}</div>
        <div>Mod. duration</div><div>${f(d.risk.modified_duration, 3)}</div><div>Convexity</div><div>${f(d.risk.convexity, 2)}</div>
        <div>DV01 / CS01 (per 100)</div><div>${f(d.risk.dv01, 4)} / ${f(d.risk.cs01, 4)}</div>
        <div>Next print expected in</div><div>~${f(d.liquidity.expected_days_to_next_print, 0)} business days</div>
      </div></div>
  </div>
  <div class="card" style="margin-top:16px">
    <div class="tabs">${[['evidence', 'Why this mark? (evidence)'], ['quote', 'Is my quote fair?'], ['exit', 'Should I sell now?'], ['stress', 'Stress test'], ['cash', 'Cash flows'], ['memo', 'AI valuation memo']]
      .map(([k, l]) => `<a data-t="${k}" class="${S.bondTab === k ? 'active' : ''}">${l}</a>`).join('')}</div>
    <div id="btab"></div></div>`;
  drawFan(h, false);
  $('#truth').onchange = e => drawFan(h, e.target.checked);
  $$('.tabs a').forEach(a => a.onclick = () => { S.bondTab = a.dataset.t; $$('.tabs a').forEach(x => x.classList.toggle('active', x === a)); bondTab(d); });
  bondTab(d);
}
function drawFan(h, truth) {
  const L = h.dates;
  const band = (lo, hi, col, lab) => [{ label: lab, data: h[hi], borderWidth: 0, pointRadius: 0, fill: false },
    { label: lab + ' ', data: h[lo], borderWidth: 0, pointRadius: 0, backgroundColor: col, fill: '-1' }];
  const tr = h.trades.filter(t => L.includes(t.date));
  const ds = [...band('lo99', 'hi99', 'rgba(37,99,235,.10)', '99%'), ...band('lo90', 'hi90', 'rgba(37,99,235,.20)', '90%'), ...band('lo50', 'hi50', 'rgba(37,99,235,.32)', '50%'),
    { label: 'Fair value (median)', data: h.median, borderColor: C.navy, borderWidth: 1.8, pointRadius: 0 },
    { label: 'Prints', type: 'scatter', data: tr.filter(t => !t.flagged).map(t => ({ x: t.date, y: t.price })), backgroundColor: C.green,
      pointRadius: tr.filter(t => !t.flagged).map(t => Math.min(7, 2.5 + Math.log10(1 + t.size_cr) * 2)), pointStyle: tr.filter(t => !t.flagged).map(t => t.break ? 'rectRot' : 'circle') },
    { label: 'Off-market prints', type: 'scatter', data: tr.filter(t => t.flagged).map(t => ({ x: t.date, y: t.price })), backgroundColor: C.red, borderColor: C.red, pointStyle: 'crossRot', pointRadius: 7, borderWidth: 2 }];
  if (truth && h.truth) ds.push({ label: 'Simulated truth', data: h.truth, borderColor: C.amber, borderDash: [5, 4], borderWidth: 1.4, pointRadius: 0 });
  // y-range from the 99% band after the prior burn-in, so day-0 prior width doesn't flatten the chart
  const skip = Math.min(20, Math.floor(L.length / 5));
  const ys = [...h.lo99.slice(skip), ...h.hi99.slice(skip), ...tr.filter(t => !t.flagged).map(t => t.price)];
  const pad0 = (Math.max(...ys) - Math.min(...ys)) * 0.08 + 0.05;
  const yMin = Math.floor((Math.min(...ys) - pad0) * 2) / 2, yMax = Math.ceil((Math.max(...ys) + pad0) * 2) / 2, pad = 0;
  chart('fan', { type: 'line', data: { labels: L, datasets: ds }, plugins: [asOfLine],
    options: { plugins: { legend: { labels: { filter: i => !i.text.endsWith(' ') && !['99%', '90%', '50%'].includes(i.text) } },
      tooltip: { filter: i => !['99%', '90%', '50%', '99% ', '90% ', '50% '].includes(i.dataset.label) } },
      scales: { x: { ticks: { maxTicksLimit: 10 } }, y: { min: yMin - pad, max: yMax + pad, title: { display: true, text: 'clean price' } } } } });
}
async function bondTab(d) {
  const el = $('#btab');
  if (S.bondTab === 'evidence') {
    const a = d.attribution, c = a.contributions_bps;
    el.innerHTML = `<div class="grid g2"><div>${why(`Fair-value committees and private-credit funds are criticised for marks nobody can explain (two lenders marked the same loan 83.5 vs 97). TrueMark decomposes every move: the filter is linear in evidence, so each print's exact impact on <b>this</b> bond is recorded.`)}
      <div class="chart-box sm"><canvas id="wf"></canvas></div><div class="small muted">Spread change ${a.from} → ${a.to}: ${f(a.start_spread_bps, 1)} → ${f(a.end_spread_bps, 1)} bps (${sgn(a.total_bps)} bps) from ${a.n_prints} prints.</div></div>
      <div><h3>Most influential evidence</h3><table><thead><tr><th>Date</th><th>Issuer</th><th>Relation</th><th class="num">Size cr</th><th class="num">Impact bps</th></tr></thead>
      <tbody>${a.top_evidence.map(t => `<tr><td>${t.date}</td><td>${esc(t.issuer)}</td><td>${t.relation.replace('_', ' ')}</td><td class="num">${f(t.size_cr, 2)}</td><td class="num" style="color:${t.impact_bps > 0 ? C.red : C.green}">${sgn(t.impact_bps, 2)}</td></tr>`).join('') || '<tr><td colspan=5 class="muted">No prints in window – mark driven by drift and rating actions.</td></tr>'}</tbody></table></div></div>`;
    const lab = ['Own prints', "Issuer's other bonds", 'Sector peers', 'Rest of market', 'Other (ratings, roll-down)'];
    const val = [c.own_bond, c.same_issuer, c.sector_peers, c.market, a.other_bps];
    chart('wf', { type: 'bar', data: { labels: lab, datasets: [{ label: 'bps contribution to spread', data: val, backgroundColor: val.map(v => v > 0 ? 'rgba(220,38,38,.7)' : 'rgba(14,159,119,.7)') }] },
      options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: 'bps (positive = spread wider = price lower)' } } } } });
  } else if (S.bondTab === 'quote') {
    el.innerHTML = `<div class="grid g2"><div>${why(`Retail investors on bond platforms often can't tell if a quote is fair: platforms earn via mark-ups, and SEBI flagged RFQ screens showing <b>current yield instead of YTM</b>. Paste the quote you were offered.`)}
      <div class="row"><label class="f">Quoted clean price<input id="qp" type="number" step="0.01" value="${(d.clean_price + 0.6).toFixed(2)}"></label>
      <label class="f">or YTM %<input id="qy" type="number" step="0.01" placeholder="e.g. 9.4"></label>
      <label class="f">Size (₹ cr)<input id="qs" type="number" step="0.01" value="0.1"></label>
      <label class="f">I want to<select id="qside"><option value="buy">buy</option><option value="sell">sell</option></select></label>
      <button class="btn" id="qgo" style="align-self:flex-end">Check quote</button></div></div><div id="qout"></div></div>`;
    $('#qgo').onclick = async () => { const py = $('#qy').value; const body = { isin: d.isin, date: dateStr(), size_cr: +$('#qs').value, side: $('#qside').value };
      if (py) body.ytm_pct = +py; else body.price = +$('#qp').value;
      try { $('#qout').innerHTML = quoteHtml(await api('/api/quote', body)); } catch (e) { toast(e.message); } };
  } else if (S.bondTab === 'exit') {
    el.innerHTML = `<div class="grid g2"><div>${why(`"I tried to sell before maturity and got an embarrassingly low quote" is the #1 complaint about Indian corporate bonds. The planner trades off the immediacy discount (learned from how this size of ticket prints) against price risk while you wait for a natural buyer (learned trade-arrival rate).`)}
      <div class="row"><label class="f">Selling size (₹ cr)<input id="es" type="number" step="0.05" value="0.25"></label>
      <label class="f">Risk aversion<select id="er"><option value="0.1">Low</option><option value="0.5" selected>Medium</option><option value="1.5">High</option></select></label>
      <button class="btn" id="ego" style="align-self:flex-end">Plan exit</button></div><div id="eout"></div></div><div class="chart-box"><canvas id="ech"></canvas></div></div>`;
    const go = async () => { try { const r = await api('/api/exit', { isin: d.isin, date: dateStr(), size_cr: +$('#es').value, risk_aversion: +$('#er').value });
      const n = r.plan[0];
      $('#eout').innerHTML = `<div class="verdict info">Sell now ≈ <b>${f(n.expected_clean, 3)}</b> (haircut ${f(n.haircut_pts, 3)} pts vs fair ${f(r.fair_clean, 3)}) → ₹${f(r.expected_proceeds_now_rs / 1e5, 2)} lakh.
        Recommended: ${r.recommended_wait_days === 0 ? 'sell now' : `wait ~${r.recommended_wait_days} business days`}.</div>
        <div class="small muted">Prints in last year: ${r.liquidity.prints_lookback} · expected time to next natural print ≈ ${f(r.liquidity.expected_days_to_next_print, 0)} business days.</div>`;
      chart('ech', { type: 'line', data: { labels: r.plan.map(p => p.wait_days + 'd'), datasets: [
        { label: 'Expected sale price', data: r.plan.map(p => p.expected_clean), borderColor: C.green, tension: .2 },
        { label: 'Worst 5%', data: r.plan.map(p => p.worst_5pct_clean), borderColor: C.red, borderDash: [5, 4] },
        { label: 'Fair value today', data: r.plan.map(() => r.fair_clean), borderColor: C.grey, pointRadius: 0 }] },
        options: { scales: { x: { title: { display: true, text: 'wait before selling' } } } } }); } catch (e) { toast(e.message); } };
    $('#ego').onclick = go; go();
  } else if (S.bondTab === 'stress') {
    el.innerHTML = `<div class="grid g2"><div>${why('Full revaluation (not duration approximation) under rate, sector, market and rating shocks — with the stressed band, so you see the range, not one number.')}
      <div class="grid g2"><label class="f">Rate shift (bp)<input id="s1" type="number" value="100"></label><label class="f">Sector spread shock (%)<input id="s2" type="number" value="0"></label>
      <label class="f">Issuer downgrade (notches)<input id="s3" type="number" value="0"></label><label class="f">Market spread shock (%)<input id="s4" type="number" value="0"></label></div>
      <div class="chips"><span class="chip" data-p="100,0,0,0">RBI +100bp</span><span class="chip" data-p="0,40,0,0">IL&FS-style sector shock</span><span class="chip" data-p="0,0,3,0">3-notch downgrade</span><span class="chip" data-p="75,30,2,20">Combined crisis</span></div>
      <button class="btn" id="sgo">Run stress</button></div><div id="sout"></div></div>`;
    $$('.chip', el).forEach(c => c.onclick = () => { c.dataset.p.split(',').forEach((v, i) => $('#s' + (i + 1)).value = v); $('#sgo').click(); });
    $('#sgo').onclick = async () => { try { const r = await api('/api/stress', { isin: d.isin, date: dateStr(), rate_shift_bp: +$('#s1').value, sector_shock_pct: +$('#s2').value, issuer_notches: +$('#s3').value, market_shock_pct: +$('#s4').value });
      $('#sout').innerHTML = `<div class="kv"><div>Base price</div><div>${f(r.base_clean, 3)}</div><div>Stressed price</div><div><b>${f(r.stressed_clean, 3)}</b></div>
        <div>P&amp;L per 100</div><div style="color:${r.pnl_pts < 0 ? C.red : C.green}"><b>${sgn(r.pnl_pts, 3)}</b></div><div>Spread</div><div>${f(r.base_spread_bps, 0)} → ${f(r.stressed_spread_bps, 0)} bps</div>
        <div>Stressed 90% band</div><div>${f(r.stressed_band90[0], 3)} – ${f(r.stressed_band90[1], 3)}</div><div>Duration-only estimate</div><div>${sgn(r.duration_approx_pnl_pts, 3)}</div>
        <div>Convexity / non-linearity error</div><div>${sgn(r.convexity_error_pts, 3)}</div></div>`; } catch (e) { toast(e.message); } };
    $('#sgo').click();
  } else if (S.bondTab === 'cash') {
    el.innerHTML = `<p class="muted small">Exact schedule (${d.daycount}, end-of-month aware), discounted on the risk-free zero curve + z-spread. Accrued: ${f(d.accrued, 4)}.</p>
      <div class="scroll" style="max-height:340px"><table><thead><tr><th>Date</th><th class="num">Years</th><th class="num">Cash flow</th><th class="num">Zero rate</th><th class="num">DF</th><th class="num">PV</th></tr></thead><tbody>
      ${d.cashflows.map(c => `<tr><td>${c.date}</td><td class="num">${f(c.t, 3)}</td><td class="num">${f(c.amount, 4)}</td><td class="num">${pct(c.zero, 3)}</td><td class="num">${f(c.df, 5)}</td><td class="num">${f(c.pv, 4)}</td></tr>`).join('')}</tbody></table></div>`;
  } else if (S.bondTab === 'memo') {
    el.innerHTML = `${why('Auditor-ready valuation memo. If an LLM key is configured it rewrites the draft, but a <b>numeric grounding verifier</b> rejects any text containing a number the engine did not produce — no hallucinated prices.')}<button class="btn" id="mgo">Generate memo</button><div id="mout" style="margin-top:12px"></div>`;
    $('#mgo').onclick = async () => { $('#mout').innerHTML = '<span class="spinner"></span>'; try { const r = await api('/api/memo', { isin: d.isin, date: dateStr() });
      $('#mout').innerHTML = `<div class="memo">${esc(r.memo)}</div><div class="small muted" style="margin-top:6px">Method: ${r.method} · grounding: ${r.grounding.grounded ? '✅ all ' + r.grounding.n_numbers + ' numbers traced to engine output' : '⚠ ' + r.grounding.unsupported.join(', ')}${r.note ? ' · ' + esc(r.note) : ''}</div>`; } catch (e) { toast(e.message); } };
  }
}
function quoteHtml(r) {
  return `<div class="verdict ${r.tone}">${esc(r.verdict)}</div><div class="kv">
  <div>Quote</div><div>${f(r.quote_clean, 3)} (YTM ${pct(r.quote_ytm)})</div><div>Fair (median)</div><div>${f(r.fair_clean, 3)} (YTM ${pct(r.fair_ytm)})</div>
  <div>Cost vs fair</div><div><b>₹${f(r.cost_per_lakh_rs, 0)}</b> per ₹1 lakh face · ${f(r.yield_giveup_bps, 0)} bps yield</div>
  <div>Percentile (worse for you)</div><div>${pct(r.unfavourable_percentile, 1)}</div><div>z-score vs calibrated print distribution</div><div>${f(r.z, 2)}</div>
  <div>Current yield (often shown as "yield")</div><div>${pct(r.current_yield)}</div></div>${r.yield_trap_note ? `<div class="verdict warn small">${esc(r.yield_trap_note)}</div>` : ''}`;
}

// ------------------------------------------------------------------ early warning
async function warning() {
  const rows = await api('/api/shadow?date=' + dateStr());
  const bm = await api('/api/benchmark');
  const ew = bm.early_warning;
  if (!S.issuer) S.issuer = (ew && ew.distressed && ew.distressed.length) ? ew.distressed[0].issuer : rows[0].issuer;
  page().innerHTML = `<h1>Early Warning — Shadow Ratings</h1>
  <p class="sub">IL&amp;FS was rated AAA until weeks before it defaulted, then cut ~8 notches in days and debt-fund NAVs fell up to 25%. Spreads moved first.
  TrueMark inverts the (data-estimated) rating→spread curve to get a <b>probability distribution over the rating the market is pricing</b>, and alerts when it is ≥2 notches worse than the agency's with ≥80% probability.</p>
  ${ew ? `<div class="grid g4">${kpi('Distressed issuers caught (backtest)', `${ew.detected}/${ew.n_distressed}`, 'simulated deteriorations')}
    ${kpi('Median lead time', ew.median_lead_business_days != null ? f(ew.median_lead_business_days, 0) + ' days' : '–', 'before agency cut ≥2 notches')}
    ${kpi('Healthy issuers alerted', `${ew.false_alarm_issuers.length}/${ew.n_healthy_issuers}`, 'often genuine divergence – see chart')}
    ${kpi('Watch-down today', rows.filter(r => r.status === 'WATCH-DOWN').length, dateStr())}</div>` : ''}
  <div class="grid g-2-1" style="margin-top:16px">
    <div class="card"><h2 id="wtitle"></h2><div class="chart-box lg"><canvas id="wch"></canvas></div>
      <div class="small muted">Lower = riskier. Shaded = ±1σ of market-implied rating. Dashed amber = simulated true credit quality (only available on simulated data).</div></div>
    <div class="card"><h2>Issuers by rating gap</h2><div class="scroll"><table><thead><tr><th>Issuer</th><th>Agency</th><th>Implied</th><th class="num">Gap</th><th class="num">P(≥2 worse)</th></tr></thead><tbody>
    ${rows.map(r => `<tr class="click" data-i="${esc(r.issuer)}"><td>${esc(r.issuer)}</td><td>${r.agency_rating}</td><td><b>${r.implied_rating}</b></td><td class="num">${sgn(r.gap_notches, 1)}</td>
      <td class="num">${r.status === 'WATCH-DOWN' ? `<span class="pill bad">${pct(r.prob_downgrade_gap, 0)}</span>` : pct(r.prob_downgrade_gap, 0)}</td></tr>`).join('')}</tbody></table></div></div></div>`;
  $$('tr.click').forEach(tr => tr.onclick = () => { S.issuer = tr.dataset.i; drawShadow(); });
  drawShadow();
}
const RATINGS = ['AAA', 'AA+', 'AA', 'AA-', 'A+', 'A', 'A-', 'BBB+', 'BBB', 'BBB-', 'BB+', 'BB', 'B', 'C', 'D'];
async function drawShadow() {
  const s = await api('/api/shadow/' + encodeURIComponent(S.issuer));
  $('#wtitle').textContent = S.issuer;
  const hi = s.implied.map((v, i) => v + s.implied_sd[i]), lo = s.implied.map((v, i) => v - s.implied_sd[i]);
  const ds = [{ label: '+1σ', data: hi, pointRadius: 0, borderWidth: 0, fill: false }, { label: '−1σ', data: lo, pointRadius: 0, borderWidth: 0, backgroundColor: 'rgba(37,99,235,.15)', fill: '-1' },
    { label: 'Market-implied rating', data: s.implied, borderColor: C.blue, pointRadius: 0, borderWidth: 1.8 },
    { label: 'Agency rating', data: s.agency, borderColor: C.navy, stepped: true, pointRadius: 0, borderWidth: 2.2 },
    { label: 'P(≥2 notches worse)', data: s.prob_worse, borderColor: 'rgba(220,38,38,.6)', yAxisID: 'p', pointRadius: 0, borderWidth: 1 }];
  if (s.true_implied) ds.push({ label: 'True credit quality (sim)', data: s.true_implied, borderColor: C.amber, borderDash: [5, 4], pointRadius: 0, borderWidth: 1.3 });
  const all = [...s.agency, ...s.implied.slice(10), ...(s.true_implied || [])];
  const yLo = Math.max(-0.5, Math.floor(Math.min(...all)) - 1), yHi = Math.min(14, Math.ceil(Math.max(...all)) + 1);
  chart('wch', { type: 'line', data: { labels: s.dates, datasets: ds }, plugins: [asOfLine], options: {
    plugins: { legend: { labels: { filter: i => !i.text.includes('σ') } }, tooltip: { callbacks: { label: c => c.dataset.yAxisID === 'p' ? `P = ${pct(c.raw, 0)}` : `${c.dataset.label}: ${RATINGS[Math.max(0, Math.min(14, Math.round(c.raw)))] || ''} (${f(c.raw, 2)})` } } },
    scales: { x: { ticks: { maxTicksLimit: 10 } }, y: { reverse: true, min: yLo, max: yHi, ticks: { stepSize: 1, callback: v => RATINGS[v] || '' }, title: { display: true, text: 'rating notch' } },
      p: { position: 'right', min: 0, max: 1, grid: { display: false }, ticks: { callback: v => pct(v, 0) } } } } });
}

// ------------------------------------------------------------------ investor desk
async function investor() {
  if (!S.universe) S.universe = await api('/api/universe?date=' + dateStr());
  const opts = S.universe.map(r => `<option value="${r.isin}">${esc(r.issuer)} · ${r.isin}</option>`).join('');
  page().innerHTML = `<h1>Investor Desk</h1><p class="sub">Tools for the people who get hurt most by opaque marks: retail buyers on bond platforms and investors in funds holding illiquid paper.</p>
  <div class="grid g2">
    <div class="card"><h2>Quote fairness checker</h2>${why('Is the price a platform or dealer offered me fair? Uses the <b>calibrated next-print distribution</b> (size-aware), not a single fair value — so it knows the difference between a normal spread and a mark-up.')}
      <div class="row"><select id="qb">${opts}</select></div>
      <div class="row" style="margin-top:8px"><label class="f">Clean price<input id="qp2" type="number" step="0.01" placeholder="e.g. 101.25"></label><label class="f">or YTM %<input id="qy2" type="number" step="0.01"></label>
      <label class="f">Size (₹ cr)<input id="qs2" type="number" value="0.1" step="0.01"></label><label class="f">Side<select id="qd2"><option>buy</option><option>sell</option></select></label>
      <button class="btn" id="qgo2" style="align-self:flex-end">Check</button></div><div id="qout2"></div></div>
    <div class="card"><h2>Mark dispute arbiter</h2>${why('By end-2025 different managers\' marks on the <b>same</b> private-credit instrument were ~5 points apart on average (PIMCO); one loan was carried at 83.5 by one lender and 97 by another. Enter competing marks to see which are statistically defensible.')}
      <div class="row"><select id="db">${opts}</select></div>
      <textarea id="dm" style="min-height:90px;margin-top:8px">Fund A, 97.0\nFund B, 93.5\nValuation agency, 95.8</textarea>
      <button class="btn" id="dgo">Arbitrate</button><div id="dout"></div></div></div>`;
  const stale = S.universe.filter(r => r.days_since_trade == null || r.days_since_trade > 40).sort((a, b) => b.width_90_pts - a.width_90_pts);
  const dflt = S.isin || (stale[Math.floor(stale.length / 2)] || S.universe[0]).isin;
  $('#qb').value = dflt; $('#db').value = dflt;
  const fillMarks = () => { const r = S.universe.find(x => x.isin === $('#db').value); const w = r.hi90 - r.lo90;
    $('#dm').value = `Fund A, ${(r.hi90 + 0.6 * w + 0.05).toFixed(2)}\nFund B, ${(r.clean_price - 0.3 * w).toFixed(2)}\nValuation agency, ${(r.clean_price + 0.1 * w).toFixed(2)}`; };
  const fillQ = () => { const r = S.universe.find(x => x.isin === $('#qb').value); $('#qp2').value = (r.clean_price + 0.75).toFixed(2); };
  $('#db').onchange = fillMarks; $('#qb').onchange = fillQ; fillMarks(); fillQ();
  $('#qgo2').onclick = async () => { const body = { isin: $('#qb').value, date: dateStr(), size_cr: +$('#qs2').value, side: $('#qd2').value };
    if ($('#qy2').value) body.ytm_pct = +$('#qy2').value; else body.price = +$('#qp2').value;
    try { $('#qout2').innerHTML = quoteHtml(await api('/api/quote', body)); } catch (e) { toast(e.message); } };
  $('#dgo').onclick = async () => { const marks = $('#dm').value.split('\n').map(l => l.split(',')).filter(p => p.length >= 2).map(p => ({ label: p[0].trim(), price: +p[p.length - 1] }));
    try { const r = await api('/api/dispute', { isin: $('#db').value, date: dateStr(), marks });
      $('#dout').innerHTML = `<div class="verdict ${r.marks.every(m => m.inside_90) ? 'ok' : 'warn'}">${esc(r.verdict)}</div>
      <div class="small muted">Fair ${f(r.fair_clean, 3)} · 90% band ${f(r.band90[0], 3)} – ${f(r.band90[1], 3)}${r.gap ? ` · max gap ${f(r.gap.max_gap_pts, 2)} pts = ${f(r.gap.gap_vs_band, 2)}× band width` : ''}</div>
      <table style="margin-top:8px"><thead><tr><th>Mark</th><th class="num">Price</th><th class="num">vs fair</th><th class="num">Percentile</th><th>In 90%?</th></tr></thead><tbody>
      ${r.marks.map(m => `<tr><td>${esc(m.label)}</td><td class="num">${f(m.price, 2)}</td><td class="num">${sgn(m.distance_from_fair_pts, 2)}</td><td class="num">${pct(m.price_percentile, 1)}</td><td>${m.inside_90 ? '<span class="pill ok">yes</span>' : '<span class="pill bad">no</span>'}</td></tr>`).join('')}</tbody></table>`; } catch (e) { toast(e.message); } };
}

// ------------------------------------------------------------------ fund lab
async function fund() {
  page().innerHTML = `<h1>Fund &amp; NAV Lab</h1><p class="sub">In 2020 Franklin Templeton wound up six debt schemes holding illiquid paper; gated private-credit funds pay redeemers at reported marks.
  If marks are stale, <b>redeeming investors are paid more than fair value at the expense of those who stay</b>, and smoothed marks hide risk ("volatility laundering").</p>
  <div class="grid g-2-1"><div class="card"><h2>Holdings <span class="muted small">(isin, face ₹ cr[, reported price]) — prefilled with a sample credit-risk fund</span></h2>
    <textarea id="hold"></textarea><div class="row"><label class="f">Redemptions as % of fund<input id="red" type="range" min="0" max="60" value="20"></label><span id="redv">20%</span>
    <button class="btn" id="pgo">Value fund</button></div></div>
    <div class="card" id="nav"><span class="spinner"></span></div></div>
  <div class="grid g2" style="margin-top:16px"><div class="card"><h2>Stale marks vs honest marks (NAV path)</h2><div class="chart-box"><canvas id="vl"></canvas></div><div id="vls" class="small"></div></div>
    <div class="card"><h2>Holdings</h2><div class="scroll" style="max-height:360px"><table id="ht"></table></div></div></div>`;
  const r0 = await api('/api/portfolio', { date: dateStr(), redemption_frac: 0.2 });
  $('#hold').value = r0.holdings.map(h => `${h.isin}, ${h.face_cr}`).join('\n');
  $('#red').oninput = e => $('#redv').textContent = e.target.value + '%';
  const run = async () => {
    const holdings = $('#hold').value.split('\n').map(l => l.split(',').map(x => x.trim())).filter(p => p[0]).map(p => { const o = { isin: p[0], face_cr: +p[1] }; if (p[2]) o.reported_price = +p[2]; return o; });
    try {
      const [r, v] = await Promise.all([api('/api/portfolio', { holdings, date: dateStr(), redemption_frac: +$('#red').value / 100 }), api('/api/laundering', { holdings })]);
      $('#nav').innerHTML = `<h2>NAV with honest uncertainty</h2><div class="muted small">Fair value (clean)</div><div class="big">₹${f(r.fair_value_cr, 2)} cr</div>
      <div class="muted">90% band ₹${f(r.band90_cr[0], 2)} – ${f(r.band90_cr[1], 2)} cr (σ ₹${f(r.sd_cr, 3)} cr)</div>
      <div class="kv" style="margin-top:10px"><div>Reported NAV (stale last-print marks)</div><div>₹${f(r.reported_value_cr, 2)} cr</div>
      <div>Gap vs fair</div><div style="color:${r.nav_gap_cr > 0 ? C.red : C.green}"><b>${sgn(r.nav_gap_cr, 3)} cr (${sgn(r.nav_gap_pct, 2)}%)</b> · ${f(r.nav_gap_z, 1)}σ</div>
      <div>Wealth transferred at ${f(r.redemption_frac * 100, 0)}% redemptions</div><div><b>₹${f(Math.abs(r.wealth_transfer_cr) * 100, 2)} lakh</b> ${r.wealth_transfer_cr > 0 ? 'from stayers → redeemers' : 'from redeemers → stayers'}</div>
      <div>σ if bonds were independent</div><div>₹${f(r.sd_if_independent_cr, 3)} cr</div><div>σ if perfectly correlated</div><div>₹${f(r.sd_if_perfectly_correlated_cr, 3)} cr</div>
      <div>Avg. posterior correlation</div><div>${f(r.avg_pairwise_corr, 2)}</div></div>
      <p class="small muted">Correlations come from the filter's joint posterior (shared market/sector factors), not an assumption.</p>`;
      $('#ht').innerHTML = `<thead><tr><th>Issuer</th><th class="num">Face cr</th><th class="num">Fair</th><th class="num">Reported</th><th class="num">σ log-spread</th></tr></thead><tbody>${r.rows.map(x => `<tr class="click" data-isin="${x.isin}"><td>${esc(x.issuer)}</td><td class="num">${f(x.face_cr, 1)}</td><td class="num">${f(x.fair_clean, 3)}</td><td class="num">${f(x.reported_clean, 3)}</td><td class="num">${f(x.log_spread_sd, 3)}</td></tr>`).join('')}</tbody>`;
      $$('#ht tr.click').forEach(tr => tr.onclick = () => goBond(tr.dataset.isin));
      const ds = [{ label: 'TrueMark marks', data: v.fair, borderColor: C.blue, pointRadius: 0, borderWidth: 1.6 }, { label: 'Stale last-print marks', data: v.stale, borderColor: C.grey, pointRadius: 0, borderWidth: 1.6, stepped: true }];
      if (v.truth) ds.push({ label: 'True value (sim)', data: v.truth, borderColor: C.amber, borderDash: [5, 4], pointRadius: 0, borderWidth: 1.2 });
      chart('vl', { type: 'line', data: { labels: v.dates, datasets: ds }, plugins: [asOfLine], options: { scales: { x: { ticks: { maxTicksLimit: 8 } }, y: { title: { display: true, text: '₹ cr' } } } } });
      const fs = v.fair_stats, ss = v.stale_stats, ts = v.truth_stats;
      $('#vls').innerHTML = `<table style="margin-top:8px"><thead><tr><th>Metric</th><th class="num">Stale book</th><th class="num">TrueMark</th>${ts ? '<th class="num">Truth</th>' : ''}</tr></thead><tbody>
        ${ss.tracking_rmse_cr != null ? `<tr><td>Tracking error vs true NAV (₹ cr)</td><td class="num">${f(ss.tracking_rmse_cr, 2)}</td><td class="num"><b>${f(fs.tracking_rmse_cr, 2)}</b></td><td class="num">0</td></tr>
        <tr><td>Correlation with true weekly moves</td><td class="num">${f(ss.weekly_corr_with_truth, 2)}</td><td class="num"><b>${f(fs.weekly_corr_with_truth, 2)}</b></td><td class="num">1</td></tr>` : ''}
        <tr><td>Largest one-day NAV jump</td><td class="num">${f(ss.max_daily_jump_pct, 2)}%</td><td class="num">${f(fs.max_daily_jump_pct, 2)}%</td>${ts ? `<td class="num">${f(ts.max_daily_jump_pct, 2)}%</td>` : ''}</tr>
        <tr><td>Weekly vol (annualised)</td><td class="num">${f(ss.weekly_ann_vol_pct, 2)}%</td><td class="num">${f(fs.weekly_ann_vol_pct, 2)}%</td>${ts ? `<td class="num">${f(ts.weekly_ann_vol_pct, 2)}%</td>` : ''}</tr>
        <tr><td>Max drawdown</td><td class="num">${f(ss.max_drawdown_pct, 2)}%</td><td class="num">${f(fs.max_drawdown_pct, 2)}%</td>${ts ? `<td class="num">${f(ts.max_drawdown_pct, 2)}%</td>` : ''}</tr></tbody></table>
        <p class="small muted">Stale books sit still while credit drifts, then jump when a bond finally prints — risk is hidden, then dumped on whoever is still invested. Honest marks follow the true value more closely between prints.</p>`;
    } catch (e) { toast(e.message); }
  };
  $('#pgo').onclick = run; run();
}

// ------------------------------------------------------------------ calibration lab
async function calibration() {
  const [b, t] = await Promise.all([api('/api/benchmark'), api('/api/calibration/trace')]);
  const m = b.next_trade, tm = m['TrueMark (robust Kalman + ACI)'];
  page().innerHTML = `<h1>Calibration Lab</h1><p class="sub">Out-of-sample proof. Hyper-parameters were fitted on the first ${b.fit_end_day} days only; everything below is scored on the remaining
  ${b.n_test_trades} prints. "Coverage 90%" means: did the next print land inside the 90% interval published the day before?</p>
  <div class="grid g6">${kpi('Next-print MAE', f(tm.mae_bps, 1) + ' bps', 'vs ' + f(m['Last-trade carry (stale mark)'].mae_bps, 1) + ' stale mark')}
    ${kpi('90% coverage', pct(tm.coverage_90, 1), 'Kupiec p=' + f(tm.kupiec_90.p_value, 2))}
    ${b.latent_truth ? kpi('True-value MAE', f(b.latent_truth.truemark_mae_bps, 1) + ' bps', 'vs ' + f(b.latent_truth.stale_mark_mae_bps, 1) + ' stale (all bond-days)') : ''}
    ${b.latent_truth && b.latent_truth.never_traded_truemark_mae_bps ? kpi('Never-printed bonds', f(b.latent_truth.never_traded_truemark_mae_bps, 1) + ' bps', 'cov90 ' + pct(b.latent_truth.never_traded_coverage_90, 1)) : ''}
    ${b.manipulation ? kpi('Manipulation print moves mark', f(b.manipulation.truemark_median_move_bps, 1) + ' bps', 'vs ' + f(b.manipulation.last_trade_median_move_bps, 0) + ' bps stale mark') : ''}
    ${kpi('Engine speed', f(b.timings.us_per_trade_update, 0) + ' µs', 'per print update')}</div>
  <div class="card" style="margin-top:16px"><h2>Method comparison (out-of-sample next print)</h2><table><thead><tr><th>Method</th><th class="num">MAE bps</th><th class="num">RMSE bps</th><th class="num">Coverage 90%</th><th class="num">Width 90% bps</th><th class="num">Winkler score</th><th class="num">Kupiec p</th></tr></thead>
  <tbody>${Object.entries(m).map(([k, v]) => `<tr><td>${k.startsWith('TrueMark') ? '<b>' + k + '</b>' : k}</td><td class="num">${f(v.mae_bps, 2)}</td><td class="num">${f(v.rmse_bps, 2)}</td><td class="num">${v.coverage_90 != null ? pct(v.coverage_90, 1) : '–'}</td>
    <td class="num">${f(v.width_90_bps, 1)}</td><td class="num">${f(v.winkler_90_bps, 1)}</td><td class="num">${v.kupiec_90 ? f(v.kupiec_90.p_value, 3) : '–'}</td></tr>`).join('')}</tbody></table>
    <p class="small muted">Kupiec p &gt; 0.05 ⇒ coverage statistically consistent with nominal. Lower Winkler = sharper and still calibrated.</p></div>
  <div class="grid g3" style="margin-top:16px">
    <div class="card"><h2>Reliability diagram</h2><div class="chart-box sm"><canvas id="rel"></canvas></div></div>
    <div class="card"><h2>PIT histogram</h2><div class="chart-box sm"><canvas id="pit"></canvas></div><div class="small muted">Flat = the whole predictive distribution is calibrated, not just one quantile.</div></div>
    <div class="card"><h2>Error vs staleness</h2><div class="chart-box sm"><canvas id="stl"></canvas></div><div class="small muted">TrueMark's advantage grows exactly where the problem is: bonds that haven't printed.</div></div></div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><h2>Adaptive conformal: working α<sub>t</sub> for the 90% interval</h2><div class="chart-box sm"><canvas id="aci"></canvas></div>
      <div class="small muted">ACI tightens/loosens online when the regime changes (e.g. the sector stress event) — long-run coverage holds even for adversarial sequences (Gibbs &amp; Candès 2021).</div></div>
    <div class="card"><h2>Interval coverage by staleness</h2><table><thead><tr><th>Since last print</th><th class="num">n</th><th class="num">TrueMark MAE</th><th class="num">Stale MAE</th><th class="num">Matrix MAE</th><th class="num">Cov 90%</th><th class="num">Width</th></tr></thead>
      <tbody>${b.staleness.map(s => `<tr><td>${s.bucket}</td><td class="num">${s.n}</td><td class="num"><b>${f(s.truemark_mae_bps, 1)}</b></td><td class="num">${f(s.last_trade_mae_bps, 1)}</td><td class="num">${f(s.matrix_mae_bps, 1)}</td><td class="num">${pct(s.truemark_coverage_90, 1)}</td><td class="num">${f(s.truemark_width_90_bps, 0)}</td></tr>`).join('')}</tbody></table>
      ${b.ablation_no_robust ? `<p class="small">Ablation — without robust gating / break detection, true-value MAE rises from ${f(b.ablation_no_robust.latent_mae_bps_robust, 2)} to ${f(b.ablation_no_robust.latent_mae_bps, 2)} bps.</p>` : ''}
      ${b.manipulation ? `<p class="small">Off-market print detection: recall ${pct(b.manipulation.flag_recall, 0)}, precision ${pct(b.manipulation.flag_precision, 0)}. p95 mark move from a manipulative print: ${f(b.manipulation.truemark_p95_move_bps, 1)} bps (stale mark: ${f(b.manipulation.last_trade_p95_move_bps, 0)} bps).</p>` : ''}</div></div>`;
  const lv = b.calibration.map(c => c.level);
  const pts = arr => lv.map((x, i) => ({ x, y: arr[i] }));
  chart('rel', { type: 'scatter', data: { datasets: [
    { label: 'Ideal', data: [{ x: 0.45, y: 0.45 }, { x: 1, y: 1 }], borderColor: C.grey, borderDash: [4, 4], pointRadius: 0, showLine: true },
    { label: 'TrueMark (conformal)', data: pts(b.calibration.map(c => c.conformal_coverage)), borderColor: C.green, backgroundColor: C.green, pointRadius: 4, showLine: true },
    { label: 'Gaussian (no conformal)', data: pts(b.calibration.map(c => c.gaussian_coverage)), borderColor: C.red, backgroundColor: C.red, pointRadius: 3, showLine: true }] },
    options: { interaction: { mode: 'nearest', intersect: false }, scales: { x: { min: 0.45, max: 1, title: { display: true, text: 'nominal coverage' } }, y: { title: { display: true, text: 'empirical coverage' }, min: 0.45, max: 1 } } } });
  chart('pit', { type: 'bar', data: { labels: [...Array(10)].map((_, i) => (i / 10).toFixed(1)), datasets: [
    { label: 'Conformal PIT', data: b.pit.conformal, backgroundColor: 'rgba(14,159,119,.7)' }, { label: 'Gaussian PIT', data: b.pit.gaussian, backgroundColor: 'rgba(148,163,184,.6)' }] } });
  chart('stl', { type: 'bar', data: { labels: b.staleness.map(s => s.bucket), datasets: [
    { label: 'TrueMark', data: b.staleness.map(s => s.truemark_mae_bps), backgroundColor: C.green }, { label: 'Stale mark', data: b.staleness.map(s => s.last_trade_mae_bps), backgroundColor: C.grey },
    { label: 'Matrix', data: b.staleness.map(s => s.matrix_mae_bps), backgroundColor: '#cbd5e1' }] }, options: { scales: { y: { title: { display: true, text: 'MAE bps' } } } } });
  const k90 = t.levels.findIndex(x => Math.abs(x - 0.9) < 1e-6);
  chart('aci', { type: 'line', data: { labels: t.dates, datasets: [{ label: 'α_t (target 0.10)', data: t.alpha_t[k90], borderColor: C.purple, pointRadius: 0, borderWidth: 1.4 },
    { label: 'upper multiplier q_hi', data: t.q_hi[k90], borderColor: C.blue, pointRadius: 0, borderWidth: 1, yAxisID: 'q' }, { label: 'lower multiplier |q_lo|', data: t.q_lo[k90].map(Math.abs), borderColor: C.amber, pointRadius: 0, borderWidth: 1, yAxisID: 'q' }] },
    plugins: [asOfLine], options: { scales: { x: { ticks: { maxTicksLimit: 8 } }, y: { title: { display: true, text: 'α_t' } }, q: { position: 'right', grid: { display: false }, title: { display: true, text: 'σ multiplier' } } } } });
}

// ------------------------------------------------------------------ AI studio
const SAMPLE_TS = `INFORMATION MEMORANDUM – KEY TERMS
Issuer: Kaveri Developers Limited
Instrument: Senior secured, rated, listed, redeemable non-convertible debentures
Credit Rating: CRISIL A+ (Stable)
Issue Size: Rs. 250 crore
Coupon Rate: 9.85% per annum, payable annually
Day Count Convention: Actual/365
Deemed Date of Allotment: 15-Mar-2025
Redemption Date: 15-Mar-2029
Call Option: Issuer call option on 15-Mar-2028 at par`;
const SAMPLE_NEWS = `Rating agency has downgraded the long-term debt of {ISSUER} by two notches and placed it on rating watch with negative implications, citing a sharp deterioration in liquidity and delays in collections, the company said in an exchange filing.`;
async function ai() {
  const st = await api('/api/llm');
  const iss = S.summary ? (await api('/api/shadow?date=' + dateStr()))[0].issuer : 'Kaveri Developers';
  page().innerHTML = `<h1>AI Studio</h1><p class="sub">LLMs here <b>never produce a price</b>. They turn unstructured text into validated inputs, and turn engine output into plain language —
  behind a numeric grounding verifier. Every feature has a deterministic offline fallback, so nothing breaks without an API key.</p>
  <div class="card" style="margin-bottom:16px"><div class="row" style="justify-content:space-between"><div><b>LLM provider:</b> ${st.available ? `<span class="pill ok">${esc(st.provider)} · ${esc(st.model)}</span>` : '<span class="pill">offline – rule-based fallbacks active</span>'}
    <span class="small muted">calls ${st.calls} · failures ${st.failures}${st.last_latency_ms ? ' · last ' + st.last_latency_ms + ' ms' : ''}</span></div>
    <div class="small muted">Enable free LLMs: set <code>GROQ_API_KEY</code>, <code>GEMINI_API_KEY</code> or <code>OPENROUTER_API_KEY</code> (or <code>OLLAMA_HOST</code>) before <code>make run</code>.</div></div></div>
  <div class="grid g2">
    <div class="card"><h2>Ask TrueMark</h2><div class="chips">${['Which issuers look riskier than their rating?', `What is ${iss} worth?`, `Why did ${iss} move?`, `If I sell 25 lakh of ${iss} now what will I get?`, 'How accurate is the model?', `What if rates rise 150 bps for ${iss}?`]
      .map(q => `<span class="chip">${esc(q)}</span>`).join('')}</div>
      <div class="chat" id="chat">${S.chat.map(chatHtml).join('')}</div>
      <div class="row" style="margin-top:10px"><input id="cq" style="flex:1" placeholder="Ask about any bond, quote, risk or the model…"><button class="btn" id="cgo">Ask</button></div></div>
    <div class="grid" style="gap:16px">
      <div class="card"><h2>Term sheet to fair price</h2>${why('Yubi\'s core flow is new debt issuance. Paste an IM/term sheet: fields are extracted (LLM or rules), <b>cross-checked</b> between both, validated by constructing the instrument, then priced from issuer / sector / rating evidence — including the <b>fair coupon at par</b>.')}
        <textarea id="ts">${esc(SAMPLE_TS)}</textarea><button class="btn" id="tsgo">Parse &amp; price</button><div id="tsout"></div></div>
      <div class="card"><h2>News what-if</h2>${why('A headline is a Kalman <b>intervention</b>: a jump in the issuer\'s latent credit state whose expected size = severity × source confidence. Doubtful news moves the mark little but <b>widens the band</b>; severe events spill over to the sector (IL&amp;FS-style contagion).')}
        <textarea id="nw" style="min-height:100px">${esc(SAMPLE_NEWS.replace('{ISSUER}', iss))}</textarea><button class="btn" id="nwgo">Analyse headline</button><div id="nwout"></div></div></div></div>`;
  const send = async (q) => { if (!q) return; S.chat.push({ role: 'u', text: q }); drawChat(); $('#cq').value = '';
    try { const r = await api('/api/ask', { question: q, date: dateStr() }); S.chat.push({ role: 'a', text: r.answer, meta: `tool: ${r.tool} · route: ${r.route_method} · answer: ${r.answer_method}${r.grounding ? (r.grounding.grounded ? ' · grounded ✅' : ' · LLM text rejected ⚠') : ''}` }); }
    catch (e) { S.chat.push({ role: 'a', text: 'Error: ' + e.message }); } drawChat(); };
  $$('.chip').forEach(c => c.onclick = () => send(c.textContent));
  $('#cgo').onclick = () => send($('#cq').value.trim()); $('#cq').onkeydown = e => { if (e.key === 'Enter') send($('#cq').value.trim()); };
  $('#tsgo').onclick = async () => { $('#tsout').innerHTML = '<span class="spinner"></span>'; try { const r = await api('/api/termsheet', { text: $('#ts').value, date: dateStr() });
    const fl = r.fields; const p = r.pricing;
    $('#tsout').innerHTML = `<div class="small muted" style="margin:8px 0">Extraction: ${r.method} · ${r.valid ? '<span class="pill ok">valid instrument</span>' : '<span class="pill bad">invalid</span>'}</div>
      ${r.warnings.length ? `<div class="verdict warn small">${r.warnings.map(esc).join('<br>')}</div>` : ''}
      <div class="kv"><div>Issuer</div><div>${esc(fl.issuer)}</div><div>Coupon</div><div>${f(fl.coupon_pct, 3)}%</div><div>Maturity</div><div>${fl.maturity}</div><div>Frequency</div><div>${fl.frequency}</div><div>Day count</div><div>${fl.daycount || 'ACT/365F (default)'}</div><div>Rating</div><div>${fl.rating_agency || ''} ${fl.rating || '–'}</div><div>Sector</div><div>${fl.sector || '–'}</div><div>Calls</div><div>${(fl.call_dates || []).join(', ') || '–'}</div></div>
      ${p ? `<div class="verdict info">Fair price <b>${f(p.clean_price, 3)}</b> (90%: ${f(p.bands['90'][0], 2)} – ${f(p.bands['90'][1], 2)}) · spread ${f(p.spread_bps, 0)} bps · fair coupon at par <b>${p.fair_coupon_at_par != null ? pct(p.fair_coupon_at_par) : '–'}</b><br><span class="small">Evidence: ${esc(p.evidence)}</span></div>` : ''}`; } catch (e) { toast(e.message); } };
  $('#nwgo').onclick = async () => { $('#nwout').innerHTML = '<span class="spinner"></span>'; try { const r = await api('/api/news', { text: $('#nw').value, date: dateStr() }); const ev = r.event;
    $('#nwout').innerHTML = `<div class="kv" style="margin-top:8px"><div>Issuer</div><div>${esc(ev.issuer || '–')}</div><div>Direction / severity</div><div>${ev.direction > 0 ? 'credit worse' : ev.direction < 0 ? 'credit better' : 'neutral'} / ${ev.severity}</div><div>Confidence</div><div>${f(ev.confidence, 2)}</div><div>Method</div><div>${ev.method}</div></div>
      ${r.note ? `<div class="verdict info small">${esc(r.note)}</div>` : ''}
      ${r.what_if ? `<div class="small muted" style="margin-top:8px">Jump in issuer log-spread: mean ${sgn(r.what_if.jump_mean_log, 3)}, sd ${f(r.what_if.jump_sd_log, 3)}; sector spill-over ${sgn(r.what_if.sector_spillover_log, 3)}</div><table><thead><tr><th>Bond</th><th class="num">Before</th><th class="num">After</th><th class="num">Δ</th><th class="num">90% band before → after</th></tr></thead><tbody>
      ${r.what_if.affected.slice(0, 10).map(a => `<tr><td>${esc(a.issuer)}${a.same_issuer ? '' : ' <span class="pill">peer</span>'}</td><td class="num">${f(a.before_clean, 2)}</td><td class="num">${f(a.after_clean, 2)}</td><td class="num" style="color:${a.change_pts < 0 ? C.red : C.green}">${sgn(a.change_pts, 2)}</td><td class="num">${f(a.before_band90[0], 2)}–${f(a.before_band90[1], 2)} → <b>${f(a.after_band90[0], 2)}–${f(a.after_band90[1], 2)}</b></td></tr>`).join('')}</tbody></table>` : ''}`; } catch (e) { toast(e.message); } };
}
function chatHtml(m) { return `<div class="msg ${m.role}">${esc(m.text)}${m.meta ? `<div class="meta">${esc(m.meta)}</div>` : ''}</div>`; }
function drawChat() { const c = $('#chat'); if (!c) return; c.innerHTML = S.chat.map(chatHtml).join(''); c.scrollTop = c.scrollHeight; }

// ------------------------------------------------------------------ data
async function data() {
  const s = S.summary;
  page().innerHTML = `<h1>Data &amp; Scenarios</h1><p class="sub">Run the engine on a fresh unseen market (any seed, harsher conditions) or on your own CSVs. Nothing is hard-coded: priors, noise levels and the rating curve are re-estimated from whatever data is loaded.</p>
  <div class="grid g2"><div class="card"><h2>Generate a new market</h2>
    <div class="grid g2"><label class="f">Seed<input id="g_seed" type="number" value="${(s.seed || 7) + 1}"></label><label class="f">Issuers<input id="g_iss" type="number" value="48"></label>
    <label class="f">Business days<input id="g_days" type="number" value="500"></label><label class="f">Off-market print rate<input id="g_out" type="number" step="0.01" value="0.02"></label>
    <label class="f">Liquidity multiplier<input id="g_liq" type="number" step="0.1" value="1"></label><label class="f">Distressed issuers<input id="g_dist" type="number" value="3"></label>
    <label class="f">Sector stress event<select id="g_st"><option value="true">yes</option><option value="false">no</option></select></label></div>
    <div class="chips"><span class="chip" data-p="0.10,1">Toxic flow (10% bad prints)</span><span class="chip" data-p="0.02,0.3">Liquidity drought</span><span class="chip" data-p="0.02,3">Liquid market</span></div>
    <button class="btn" id="ggo">Generate &amp; re-fit</button> <span id="gst" class="small muted"></span></div>
  <div class="card"><h2>Load your own data (CSV)</h2><p class="small muted">bonds.csv, trades.csv, curve.csv (NS params or date,tenor,yield), ratings.csv — schema in README. Sample files: <code>make sample-data</code>.</p>
    ${['bonds', 'trades', 'curve', 'ratings'].map(n => `<label class="f">${n}.csv<input type="file" id="u_${n}" accept=".csv"></label>`).join('')}
    <button class="btn" id="ugo" style="margin-top:8px">Upload &amp; fit</button> <span id="ust" class="small muted"></span></div></div>
  <div class="card" style="margin-top:16px"><h2>Currently loaded</h2><div class="kv" style="max-width:560px"><div>Dataset</div><div>${esc(s.name)}</div><div>Bonds / issuers / prints</div><div>${s.n_bonds} / ${s.n_issuers} / ${s.n_trades}</div>
    <div>Calendar</div><div>${s.start} → ${s.end} (${s.n_days} days)</div><div>Hyper-param fit window ends</div><div>${s.fit_end_date}</div><div>Estimated rating curve</div><div>log s = ${f(s.prior.a, 3)} + ${f(s.prior.b_notch, 3)}·notch (${s.prior.source}, n=${s.prior.n_used})</div>
    <div>Noise scales θ<sub>q</sub>, θ<sub>r</sub></div><div>${s.params.theta_q}, ${s.params.theta_r}</div><div>Build time</div><div>${f(s.load_seconds, 2)} s</div></div></div>`;
  $$('.chip').forEach(c => c.onclick = () => { const [o, l] = c.dataset.p.split(','); $('#g_out').value = o; $('#g_liq').value = l; });
  $('#ggo').onclick = async () => { const b = $('#ggo'); b.disabled = true; $('#gst').innerHTML = '<span class="spinner"></span> simulating, fitting, backtesting…';
    try { await api('/api/regenerate', { seed: +$('#g_seed').value, n_issuers: +$('#g_iss').value, n_days: +$('#g_days').value, outlier_rate: +$('#g_out').value, liquidity_scale: +$('#g_liq').value, n_distressed: +$('#g_dist').value, stress_event: $('#g_st').value === 'true' });
      await reload(); toast('New market loaded'); location.hash = 'calibration'; } catch (e) { toast(e.message); } b.disabled = false; };
  $('#ugo').onclick = async () => { const rd = async n => { const fl = $('#u_' + n).files[0]; return fl ? await fl.text() : null; };
    const body = { bonds_csv: await rd('bonds'), trades_csv: await rd('trades'), curve_csv: await rd('curve'), ratings_csv: (await rd('ratings')) || 'date,issuer,rating\n' };
    if (!body.bonds_csv || !body.trades_csv || !body.curve_csv) return toast('bonds, trades and curve CSVs are required');
    $('#ust').innerHTML = '<span class="spinner"></span>'; try { await api('/api/upload', body); await reload(); toast('Data loaded'); location.hash = 'overview'; } catch (e) { toast(e.message, 6000); $('#ust').textContent = ''; } };
}
async function reload() { S.universe = null; S.isin = null; S.issuer = null; S.chat = []; Object.values(S.charts).forEach(c => c.destroy()); S.charts = {}; await boot(); }

const PAGES = { overview, bond, warning, investor, fund, calibration, ai, data };
boot().catch(e => { page().innerHTML = `<div class="card">Failed to load: ${esc(e.message)}</div>`; });
