'use strict';

const ICONS = {
  lab: 'M9 3h6m-5 0v6l-5 8a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-8V3M8 14h8',
  chart: 'M4 4v16h16M9 15v-3m4 3V8m4 7V5',
  graph: 'M3 3h6v6H3zM15 3h6v6h-6zM9 15h6v6H9zM6 9v3h12V9m-6 3v3',
  library: 'M4 5h4v14H4zM10 5h4v14h-4zm7 1 3-1 3 13-3 1z',
  arrow: 'M4 12h15m-6-6 6 6-6 6',
  upRight: 'M7 17 17 7M7 7h10v10',
  search: 'M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM16 16l4 4',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  judge: 'M12 3v17m-5 0h10M4 7h16M7 7l-3 6h6L7 7zm10 0-3 6h6l-3-6z',
  file: 'M6 3h8l4 4v14H6zM14 3v5h4m-9 5h6m-6 4h6',
  play: 'M8 5v14l11-7z',
  clock: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zm0 4v5l3 2',
  bolt: 'm13 2-8 12h7l-1 8 8-12h-7z',
  chevron: 'm6 9 6 6 6-6',
  check: 'm5 12 4 4L19 6',
  shield: 'M12 3 4.5 6v5c0 5 3 8 7.5 10 4.5-2 7.5-5 7.5-10V6L12 3zM9 12l2 2 4-4',
  info: 'M12 10v6m0-9v.2M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z',
  stack: 'm12 3 9 5-9 5-9-5 9-5zm-9 9 9 5 9-5M3 16l9 5 9-5',
  close: 'm6 6 12 12M18 6 6 18',
  download: 'M12 3v12m-4-4 4 4 4-4M5 17v4h14v-4',
  list: 'M8 6h12M8 12h12M8 18h12M4 6h.1M4 12h.1M4 18h.1',
  code: 'm8 6-6 6 6 6m8-12 6 6-6 6m-2-15-4 18',
};
const icon = (name) => `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${ICONS[name]}"/></svg>`;
const nav = {
  lab: ['Verification Lab', 'lab'],
  benchmark: ['Benchmark', 'chart'],
  architecture: ['Architecture', 'graph'],
  corpus: ['Contract Library', 'library'],
};
const methods = { 'zero-shot': 'Zero-shot', rag: 'Single-agent RAG', debate: 'DebateRAG' };
const benchmarkOrder = ['zero-shot', 'rag', 'debate'];
const comparisonOrder = ['debate', 'rag', 'zero-shot'];
const verdicts = {
  SUPPORTED: 'Supported', REFUTED: 'Refuted', CONDITIONAL: 'Conditional',
  INSUFFICIENT_INFORMATION: 'Insufficient information', EXECUTION_FAILURE: 'Execution failure',
};
const verdictShort = {
  SUPPORTED: 'Supported', REFUTED: 'Refuted', CONDITIONAL: 'Conditional',
  INSUFFICIENT_INFORMATION: 'Insufficient', EXECUTION_FAILURE: 'Failure',
};
const roles = [
  ['retriever', 'Retriever', 'search', 'Search the contract', 'The Retriever rewrites the claim into focused queries and fetches the top passages from the selected contract. The original claim is included in the search.'],
  ['pro', 'Pro agent', 'plus', 'Build the case', 'Pro builds the strongest case for the claim using the retrieved passages. It cites exact passage IDs and acknowledges conditions or gaps.'],
  ['con', 'Con agent', 'minus', 'Challenge the case', 'Con reads the claim, passages and Pro argument. It checks exceptions, conflicting wording and limits on who can act or when.'],
  ['judge', 'Judge', 'judge', 'Decide from evidence', 'The Judge reads both arguments and the original passages, resolves objections, and assigns a verdict and a faithfulness score from 1 to 5 to each side.'],
];
const showcaseCases = [
  ['test-021', 'Adviser exception', 'shield'],
  ['test-008', 'Governing law', 'judge'],
  ['test-011', 'Term length', 'clock'],
  ['test-033', 'Missing clause', 'search'],
];
const metricOptions = {
  accuracy: ['Verdict accuracy', 'percent', 'Correct predictions out of all 40 claims. Execution failures count as errors.'],
  macro_f1: ['Macro-F1', 'decimal', 'Per-class F1 averaged equally across the four verdict labels.'],
  conditional_accuracy: ['Conditional accuracy', 'percent', 'Correct predictions among the 12 claims with conditional gold labels.'],
  citation_faithfulness: ['Citation faithfulness', 'percent', 'Share of cited, audited outputs whose passages support their conclusions.'],
  unsupported_assertion_rate: ['Unsupported assertions', 'percent', 'Share of assessed model assertions marked unsupported by the automated auditor. Lower is better.'],
  retrieval_recall_at_k: ['Retrieval recall@5', 'percent', 'Share of annotated source spans fully covered by retrieved passages on eligible runs.'],
  refusal_precision: ['Refusal precision', 'percent', 'Share of insufficient-information predictions with that same gold label.'],
  mean_latency_seconds: ['Mean latency', 'seconds', 'Mean wall-clock duration of successful predictions. Lower is faster.'],
  total_tokens: ['Recorded tokens', 'integer', 'Total provider-reported tokens across the method’s benchmark outputs.'],
  cost_usd: ['Recorded cost', 'dollars', 'Total recorded model charges in USD for the benchmark outputs.'],
};

const $ = (id) => document.getElementById(id);
const html = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);
const percent = (value) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
const decimal = (value) => value == null ? '—' : value.toFixed(3);
const seconds = (value) => value == null ? '—' : `${value.toFixed(2)} s`;
const dollars = (value) => value == null ? '—' : `$${value.toFixed(4)}`;
const integer = (value) => value == null ? '—' : value.toLocaleString('en-US');
const formatters = { percent, decimal, seconds, dollars, integer };
const statusOf = (row) => row?.result?.verdict ?? (row?.execution_status === 'failed' ? 'EXECUTION_FAILURE' : null);
const badge = (label) => label ? `<span class="badge ${label.toLowerCase().replaceAll('_', '-')}">${verdicts[label]}</span>` : '—';
const sourceMode = () => state.output?.origin === 'live' ? 'Live run' : (state.output?.caseId === data.development_id ? 'Recorded development' : 'Recorded benchmark');
const callout = (title, copy) => `<div class="callout"><strong>${title}</strong>${copy}</div>`;
const cardTitle = (title, glyph, level = 2) => `<div class="card-title"><span class="icon-tile">${icon(glyph)}</span><h${level}>${title}</h${level}></div>`;
const head = (kicker, title, copy) => `<header class="page-heading"><div class="eyebrow">${kicker}</div><h1>${title}</h1><p>${copy}</p></header>`;
const option = (value, label, current) => `<option value="${html(value)}" ${value === current ? 'selected' : ''}>${html(label)}</option>`;
const select = (id, contents, label) => `<div class="select-wrap"><select id="${id}"${label ? ` aria-label="${html(label)}"` : ''}>${contents}</select>${icon('chevron')}</div>`;
const btn = (type, label, glyph, action, value = '') => `<button type="button" class="${type}" data-action="${action}" data-value="${html(value)}">${glyph ? icon(glyph) : ''}${label}</button>`;

let data;
const state = {
  view: 'lab', mode: 'recorded', caseId: 'test-021', tab: 'verdict', activeEvidence: '',
  output: null, running: false, error: '', progress: '',
  draft: { claim: '', doc_id: '', method: 'debate', backend: 'lexical', top_k: 5, rounds: 1 },
  metric: 'accuracy', matrix: 'debate', filter: '', gold: '', page: 0,
  stage: 'retriever', corpusFilter: '', doc: 'nda020',
};

function contractTitle(doc) {
  const raw = doc.title;
  let filename = raw;
  try { filename = decodeURIComponent(raw); } catch { /* Retain the verified inventory title. */ }
  return filename.replace(/\.pdf$/i, '').replaceAll('_', ' ');
}

function validSource(src) {
  try { return ['https:', 'http:'].includes(new URL(src).protocol); } catch { return false; }
}

function caseLabel(id) {
  if (id === data.development_id) return 'Development · Two rounds';
  return `${id.toUpperCase()} · ${data.cases[id].claim}`;
}

function replay(id) {
  if (state.running || !data.cases[id]) return;
  state.mode = 'recorded';
  state.caseId = id;
  state.tab = 'verdict';
  state.activeEvidence = '';
  state.error = '';
  const item = data.cases[id];
  state.output = { origin: 'recorded', caseId: id, claim: item.claim, docId: item.target_doc_id,
                   primary: 'debate', rows: data.predictions[id] };
  state.draft.claim = item.claim;
  state.draft.doc_id = item.target_doc_id;
  announce(`${caseLabel(id)} loaded.`);
  navigate('lab');
}

function announce(message) {
  $('announcer').textContent = message;
}

function navigate(view) {
  if (location.hash !== `#${view}`) location.hash = view;
  else updatePage();
}

function updatePage() {
  const current = location.hash.slice(1);
  if (current === 'content') return;
  const view = Object.hasOwn(nav, current) ? current : 'lab';
  const changed = state.view !== view;
  state.view = view;
  $('breadcrumb').textContent = nav[view][0];
  $('navigation').innerHTML = Object.entries(nav).map(([key, [label, glyph]]) =>
    `<a class="nav-link" href="#${key}"${key === view ? ' aria-current="page"' : ''}>${icon(glyph)}<span>${label}</span></a>`).join('');
  $('view').innerHTML = { lab, benchmark, architecture, corpus }[view]();
  if (changed) {
    window.scrollTo(0, 0);
    $('content').focus({ preventScroll: true });
  }
}

function lab() {
  return `<section class="hero" aria-labelledby="hero-title">
    <div class="hero-copy">
      <div class="eyebrow">${icon('shield')} Evidence-grounded verification</div>
      <h1 id="hero-title">Put a claim<br> <span>to the test.</span></h1>
      <p>See two agents debate a contract claim and a Judge decide what the cited passages actually support.</p>
    </div>
    <div class="hero-diagram" role="img" aria-label="The Retriever supplies evidence. Pro and Con debate it before the Judge returns a verdict.">
      <div class="diagram-grid" aria-hidden="true">
        <div class="diagram-node">${icon('search')}<span>Retriever</span></div><span class="diagram-arrow">→</span>
        <div class="diagram-stack"><div class="diagram-node">${icon('plus')} Pro agent</div><div class="diagram-node">${icon('minus')} Con agent</div></div>
        <span class="diagram-arrow">→</span><div class="diagram-node judge">${icon('judge')}<span>Judge</span></div>
      </div>
      <span class="diagram-caption">Four-agent LangGraph pipeline</span>
    </div>
  </section>
  <div class="workspace-head"><h2>Verification Lab</h2><a href="#architecture">How it works ${icon('arrow')}</a></div>
  <div class="lab-grid">
    <div>
      <section class="card">
        <header class="card-head">${cardTitle('Verify a claim', 'lab', 3)}</header>
        <div class="card-body" id="claim-panel">${claimPanel()}</div>
      </section>
      <section class="card quick" aria-labelledby="quick-title">
        <h3 class="label" id="quick-title">Try a recorded example</h3>
        <div class="quick-list">${showcaseCases.map(([id, label, glyph]) => `<button class="quick-case" type="button" data-action="replay" data-value="${id}" aria-pressed="${state.mode === 'recorded' && state.output?.caseId === id}" ${state.running ? 'disabled' : ''}>${icon(glyph)}${label}</button>`).join('')}</div>
      </section>
    </div>
    <section class="card output" aria-label="Verification result" id="output">${outputPanel()}</section>
  </div>`;
}

function claimPanel() {
  const { mode, caseId, draft, running } = state;
  const selected = data.cases[caseId];
  const doc = data.documents[selected.target_doc_id];
  const live = mode === 'live';
  const info = live
    ? (data.runtime.ready ? 'Live inference uses your configured OpenRouter model.' : data.runtime.message ?? 'Launch the local app to run a new claim.')
    : 'Replay an original benchmark run instantly.';
  const pending = mode === 'recorded' && state.output?.caseId !== caseId;
  return `<div class="segmented" role="group" aria-label="Run mode">
    <button type="button" data-action="mode" data-value="recorded" aria-pressed="${!live}" ${running ? 'disabled' : ''}>${icon('clock')} Recorded replay</button>
    <button type="button" data-action="mode" data-value="live" aria-pressed="${live}" ${running ? 'disabled' : ''}>${icon('bolt')} Live run</button>
  </div>
  <p class="field-note mode-info">${icon('info')}${html(info)}</p>
  <form id="claim-form" aria-busy="${running}"><fieldset class="form-fields" ${running ? 'disabled' : ''}>
    ${live ? `<div class="form-field"><label for="claim-input">Claim to verify</label><textarea id="claim-input" name="claim" maxlength="2000" required placeholder="Enter one claim about the selected agreement">${html(draft.claim)}</textarea></div>
      <div class="form-field"><label for="doc-select">Target contract</label>${select('doc-select', Object.values(data.documents).map((item) => option(item.id, `${item.id.toUpperCase()} · ${contractTitle(item)}`, draft.doc_id)).join(''))}</div>
      <div class="form-field"><label for="method-select">Verification method</label>${select('method-select', [...comparisonOrder, 'all'].map((method) => option(method, methods[method] ?? 'Compare all three methods', draft.method)).join(''))}</div>
      ${draft.method === 'zero-shot' ? '' : `<div class="settings">
        <div class="form-field"><label for="backend-select">Retrieval index</label>${select('backend-select', ['lexical', 'semantic'].map((backend) => option(backend, backend === 'lexical' ? 'Keyword · SQLite' : 'Semantic · MiniLM', draft.backend)).join(''))}</div>
        <div class="form-field"><label for="top-k">Passages (top-k)</label><input type="number" id="top-k" min="1" max="10" value="${html(draft.top_k)}" required></div>
        ${draft.method === 'rag' ? '' : `<div class="form-field"><label for="rounds-select">Debate rounds</label>${select('rounds-select', [1, 2].map((number) => option(number, `${number} ${number === 1 ? 'round' : 'rounds'}`, draft.rounds)).join(''))}</div>`}
      </div>`}` : `<div class="record-control"><label for="case-select">Benchmark example</label>${select('case-select', Object.keys(data.cases).map((id) => option(id, caseLabel(id), caseId)).join(''))}</div>
      <div class="form-field"><div class="label">Claim to verify</div><div class="field-static claim-static">${html(selected.claim)}</div></div>
      <div class="form-field"><div class="label">Target contract</div><div class="field-static">${icon('file')}<span>${html(doc.id.toUpperCase())} · ${html(contractTitle(doc))}</span></div></div>`}
    <div class="actions">
      <button type="submit" class="primary" ${running || (live && !data.runtime.ready) ? 'disabled' : ''}>${icon(live ? 'bolt' : 'play')} ${running ? 'Verifying…' : live ? 'Verify claim' : pending ? 'Load recorded debate' : 'Replay debate'}</button>
      ${live ? '' : btn('secondary', 'View contract', 'file', 'document', doc.id)}
    </div>
  </fieldset></form>`;
}

function outputPanel() {
  const output = state.output;
  const row = output?.rows[output.primary];
  const titles = [['verdict', 'Verdict'], ['debate', 'Debate'], ['evidence', 'Evidence'], ['compare', 'Compare']];
  const count = row?.evidence?.length ?? 0;
  const tabs = titles.map(([id, title]) =>
    `<button type="button" class="tab" id="tab-${id}" role="tab" aria-selected="${state.tab === id}" aria-controls="run-panel" tabindex="${state.tab === id ? 0 : -1}" data-action="tab" data-value="${id}">${title}${id === 'evidence' && count ? ` <span class="count">${count}</span>` : ''}</button>`).join('');
  const origin = output ? `<span class="result-meta">${icon(output.origin === 'recorded' ? 'clock' : 'bolt')}${sourceMode()}</span>` : '';
  const progress = state.running
    ? `<div class="empty progress" role="status"><strong>${html(state.progress || 'Starting verification…')}</strong><span>Provider response time varies. Recorded replays are available once the run finishes.</span><span class="progress-line" aria-hidden="true"></span></div>`
    : '';
  const error = state.error ? `<p class="error" role="alert">${html(state.error)}</p>` : '';
  return `<header class="card-head">${cardTitle('Verification result', 'judge', 3)}${origin}</header>
    <div class="tabs" role="tablist" aria-label="Result details">${tabs}</div>
    <div class="output-body" role="tabpanel" tabindex="0" aria-labelledby="tab-${state.tab}" id="run-panel">
      ${progress}${error}${output && (row || Object.keys(output.rows).length) ? { verdict: showVerdict, debate: showDebate, evidence: showEvidence, compare: showComparison }[state.tab](row, output) : ''}
    </div>`;
}

function citationLinks(ids, row) {
  if (!ids?.length) return '';
  const evidence = row.evidence ?? [];
  return `<div class="citations" aria-label="Citations">${ids.map((id) => {
    const index = evidence.findIndex((hit) => hit.chunk.chunk_id === id);
    return index < 0 ? '' : `<button type="button" class="cite" data-action="citation" data-value="${html(id)}" title="${html(id)}">[${index + 1}] ${html(id)}</button>`;
  }).join('')}</div>`;
}

function rationale(text) {
  return html(text).replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
}

function showVerdict(row, output) {
  if (!row) return '';
  if (!row.result) return `<p class="error">${badge('EXECUTION_FAILURE')}<br>${html(row.error ?? 'No validated verdict was returned.')}</p>`;
  const result = row.result;
  const gold = data.cases[output.caseId]?.gold_verdict;
  const sideStats = row.method === 'debate'
    ? [['Pro faithfulness', result.pro_faithfulness == null ? '—' : `${result.pro_faithfulness}/5`],
       ['Con faithfulness', result.con_faithfulness == null ? '—' : `${result.con_faithfulness}/5`]]
    : [['Passages', integer(row.evidence?.length ?? 0)], ['Citations', integer(result.citations.length)]];
  const totals = ['total_tokens', 'cost_usd'].map((key) => {
    const values = row.usage?.map((event) => event[key]).filter(Number.isFinite);
    return values?.length ? values.reduce((sum, value) => sum + value, 0) : null;
  });
  return `<div class="verdict-panel">
    <div class="verdict-top"><span class="label">${row.method === 'debate' ? 'Judge’s verdict' : methods[row.method]}</span>${badge(result.verdict)}</div>
    <p class="rationale">${rationale(result.rationale)}</p>
    ${citationLinks(result.citations, row)}
  </div>
  <dl class="result-stats">${[...sideStats, ['Run time', seconds(row.latency_seconds)]].map(([name, value]) =>
    `<div><dt>${name}</dt><dd>${value}</dd></div>`).join('')}</dl>
  <div class="reference">
    <span>${html(row.model?.split('/').at(-1) ?? '')}${row.rounds_run != null ? ` · ${row.rounds_run} ${row.rounds_run === 1 ? 'round' : 'rounds'}` : ''}
      ${totals[0] != null ? ` · ${integer(totals[0])} tokens` : ''}${totals[1] != null ? ` · ${dollars(totals[1])}` : ''}</span>
    ${gold ? btn('quiet', 'Benchmark reference', 'list', 'reference', output.caseId) : ''}
  </div>`;
}

function showDebate(row) {
  if (!row?.debate_history?.length) return `<p class="empty">${row?.method === 'debate' ? 'No debate rounds were recorded for this result.' : 'Select DebateRAG to generate a Pro and Con transcript.'}</p>`;
  return row.debate_history.map(({ round, pro, con, assessment }) => `<details class="round" ${round === 1 ? 'open' : ''}>
    <summary>Round ${round} · ${verdicts[assessment.verdict]}</summary>
    <div class="round-body">
      ${[['pro', 'Pro agent', 'plus', pro, assessment.pro_faithfulness], ['con', 'Con agent', 'minus', con, assessment.con_faithfulness], ['judge', 'Judge assessment', 'judge', assessment, null]].map(([role, title, glyph, entry, score]) =>
        `<article class="argument ${role}"><header class="argument-head"><strong>${icon(glyph)}${title}</strong>
        ${score == null ? '' : `<span class="tiny-label">Faithfulness ${score}/5</span>`}</header>
        <p class="transcript-text">${rationale(entry.argument ?? entry.rationale)}</p>${citationLinks(entry.citations, row)}</article>`).join('')}
    </div>
  </details>`).join('');
}

function showEvidence(row) {
  if (!row?.evidence?.length) return '<p class="empty">This result has no retrieved passages.</p>';
  const cited = new Set(row.result?.citations ?? []);
  return `${row.queries?.length ? `<h4 class="section-title">Retrieval queries</h4><div class="queries">${row.queries.map((query) => `<span>${html(query)}</span>`).join('')}</div>` : ''}
    <h4 class="section-title">Source passages</h4>
    <div class="evidence-list">${row.evidence.map(({ chunk }, index) => `<details class="evidence" id="evidence-${html(chunk.chunk_id)}" ${state.activeEvidence === chunk.chunk_id || (!state.activeEvidence && index === 0) ? 'open' : ''}>
      <summary>[${index + 1}] ${html(chunk.chunk_id)}${cited.has(chunk.chunk_id) ? `<span class="tiny-label">${row.method === 'debate' ? 'Judge citation' : 'Verdict citation'}</span>` : ''}</summary>
      <div class="evidence-body">
        <p class="field-note">Source character span ${integer(chunk.start)}–${integer(chunk.end)}</p>
        <blockquote class="source-text">${html(chunk.text)}</blockquote>
        ${btn('quiet', 'Open in contract', 'file', 'passage', chunk.chunk_id)}
      </div>
    </details>`).join('')}</div>`;
}

function showComparison(_row, { rows, caseId, origin }) {
  const reference = data.cases[caseId]?.gold_verdict;
  return `${reference ? `<div class="reference" style="margin:0 0 9px"><strong>Benchmark label</strong>${badge(reference)}</div>` : ''}
    <div class="compare-grid">${comparisonOrder.map((method) => {
      const row = rows[method];
      return `<article class="compare-item">
        <header><strong>${methods[method]}</strong>${row ? badge(statusOf(row)) : '<span class="field-note">Result unavailable</span>'}</header>
        <p>${row ? rationale(row.result?.rationale ?? row.error) : (origin === 'live' ? (state.running ? 'Waiting for results.' : 'Select Compare all three methods to run this pipeline.') : 'The development smoke test recorded DebateRAG only.')}</p>
        ${row?.latency_seconds == null ? '' : `<small class="field-note">${seconds(row.latency_seconds)} · ${row.evidence?.length ?? 0} retrieved passages</small>`}
      </article>`;
    }).join('')}</div>`;
}


function metricValue(row, key) {
  return key === 'refusal_precision' ? row.refusal.precision : row[key];
}

function metricCard(title, display, note, glyph) {
  return `<article class="card metric"><span class="icon-tile">${icon(glyph)}</span>
    <span class="label">${title}</span><strong>${display}</strong><small>${note}</small></article>`;
}

function benchmark() {
  const { metrics, benchmark: summary } = data;
  const debate = metrics.methods.debate;
  const paired = metrics.paired_accuracy.rag;
  const pp = `+${(paired.accuracy_delta * 100).toFixed(1)} pp`;
  const tested = metrics.config.claim_ids.length;
  return `${head('Frozen evaluation', 'Benchmark results', 'Three architectures, one model, and the same 40 held-out contract claims. Explore the verdicts, grounding and cost of each method.')}
    <div class="metric-grid">
      ${metricCard('DebateRAG accuracy', percent(debate.accuracy), `${debate.correct} of ${tested} claims correct`, 'chart')}
      ${metricCard('Accuracy vs. RAG', pp, 'Observed paired difference', 'bolt')}
      ${metricCard('DebateRAG macro-F1', decimal(debate.macro_f1), 'Four verdict classes weighted equally', 'stack')}
      ${metricCard('Citation faithfulness', percent(debate.citation_faithfulness), 'DebateRAG · automated audit', 'shield')}
    </div>
    <div class="bench-grid">
      <section class="card chart" aria-label="Architecture comparison">
        <header class="card-head">${cardTitle('Architecture comparison', 'chart')}
          ${select('metric-select', Object.entries(metricOptions).map(([id, [name]]) => option(id, name, state.metric)).join(''), 'Comparison metric')}
        </header>
        <div class="card-body" id="chart-body">${metricChart()}</div>
      </section>
      <section class="card">
        <header class="card-head">${cardTitle('Research findings', 'search')}</header>
        <div class="card-body">
          ${callout('The accuracy gain is inconclusive', `<p>The paired 95% contract-bootstrap interval for the gain over RAG is ${(paired.bootstrap_95_interval[0] * 100).toFixed(1)} to ${(paired.bootstrap_95_interval[1] * 100).toFixed(1)} percentage points.</p><p>With identical retrieved passages, single-agent RAG scored ${percent(metrics.evidence_matched_ablation.matched_rag_accuracy)} and DebateRAG scored ${percent(metrics.evidence_matched_ablation.debate_accuracy)}.</p>`)}
          <p class="note" style="margin-top:9px">The model audit marked ${percent(debate.unsupported_assertion_rate)} of DebateRAG assertions and ${percent(metrics.methods.rag.unsupported_assertion_rate)} of RAG assertions unsupported. Human audit status: ${html(metrics.human_review.status)}.</p>
        </div>
      </section>
    </div>
    <section class="card bench-section" aria-labelledby="verdict-chart-title">
      <header class="card-head"><div class="card-title"><span class="icon-tile">${icon('chart')}</span><h2 id="verdict-chart-title">Accuracy by verdict type</h2></div></header>
      <div class="card-body">${verdictChart()}</div>
    </section>
    <section class="card bench-section">
      <header class="card-head">${cardTitle('Full comparison', 'list')}${btn('secondary', 'CSV', 'download', 'download', 'comparison.csv')}</header>
      <div class="card-body">${comparisonTable()}</div>
    </section>
    <section class="card bench-section">
      <header class="card-head">${cardTitle('Confusion matrix', 'stack')}
        ${select('matrix-select', comparisonOrder.map((method) => option(method, methods[method], state.matrix)).join(''), 'Confusion matrix method')}</header>
      <div class="card-body" id="matrix-body">${confusionTable()}</div>
    </section>
    <section class="card bench-section">
      <header class="card-head">${cardTitle('Claim explorer', 'library')}${btn('secondary', 'Failure analysis', 'file', 'report', 'analysis.txt')}</header>
      <div class="card-body">
        <div class="filters">
          <input type="search" id="case-filter" aria-label="Search benchmark claims" placeholder="Search claims or contract IDs" value="${html(state.filter)}">
          ${select('gold-filter', option('', 'All verdicts', state.gold) + Object.entries(verdicts).slice(0, 4).map(([id, label]) => option(id, label, state.gold)).join(''), 'Filter by benchmark verdict')}
        </div>
        <div id="case-results">${caseRows()}</div>
        <div class="actions">${btn('secondary', 'Class metrics', 'download', 'download', 'class-metrics.csv')}${btn('secondary', 'Full metrics', 'download', 'download', 'metrics.json')}</div>
        <p class="note" style="margin-top:9px">Benchmark v${html(summary.version)} · ${summary.contracts.test} test contracts · ${metrics.config.model.split('/').at(-1)} · keyword search at k=${metrics.config.top_k} · ${metrics.config.rounds} debate round. ${metrics.prediction_failures} execution failure counted as incorrect.</p>
      </div>
    </section>`;
}

function metricChart() {
  const key = state.metric;
  const [name, format, note] = metricOptions[key];
  const rows = benchmarkOrder.map((method) => [method, metricValue(data.metrics.methods[method], key)]);
  const max = ['percent', 'decimal'].includes(format) ? 1 : Math.max(1e-8, ...rows.map(([, value]) => value ?? 0));
  return `<div class="chart-list" aria-label="${name}">${rows.map(([method, value]) =>
    `<div class="chart-row method-${method}"><div class="chart-label"><span>${methods[method]}</span><strong>${formatters[format](value)}</strong></div>
      <div class="chart-track" aria-hidden="true"><div class="chart-fill" style="width:${(value ?? 0) / max * 100}%"></div></div></div>`).join('')}</div>
    <p class="chart-note">${note}</p>`;
}

function verdictChart() {
  const results = data.metrics.methods;
  return `<figure class="verdict-chart">
    <figcaption class="note">Share of claims correctly classified within each benchmark verdict. Every bar uses a 0–100% scale.</figcaption>
    <ul class="verdict-chart-legend" aria-label="Chart legend">${benchmarkOrder.map((method) =>
      `<li class="method-${method}">${methods[method]}</li>`).join('')}</ul>
    <div class="verdict-chart-grid">${Object.keys(results.debate.class_metrics).map((label) =>
      `<section class="verdict-chart-group" aria-labelledby="plot-${label}">
        <header><h3 id="plot-${label}">${verdicts[label]}</h3><p>${results.debate.class_metrics[label].support} test claims</p></header>
        <ul class="verdict-chart-bars" aria-label="Accuracy by method">${benchmarkOrder.map((method) => {
          const { recall, true_positives, support } = results[method].class_metrics[label];
          return `<li class="verdict-chart-bar method-${method}" style="--rate:${recall * 100}%" title="${methods[method]} · ${true_positives} of ${support} correct">
            <span class="sr-only">${methods[method]} </span><span class="verdict-chart-value">${percent(recall).replace('.0%', '%')}</span>
            <span class="verdict-chart-fill" aria-hidden="true"></span>
          </li>`;
        }).join('')}</ul>
      </section>`).join('')}</div>
  </figure>`;
}

function comparisonTable() {
  const order = ['accuracy', 'macro_f1', 'conditional_accuracy', 'retrieval_recall_at_k', 'refusal_precision',
                 'citation_faithfulness', 'unsupported_assertion_rate', 'mean_latency_seconds', 'total_tokens', 'cost_usd'];
  return `<div class="table-wrap"><table><thead><tr><th scope="col">Metric</th>${benchmarkOrder.map((k) => `<th scope="col">${methods[k]}</th>`).join('')}</tr></thead>
    <tbody>${order.map((key) => `<tr><th scope="row">${metricOptions[key][0]}</th>${benchmarkOrder.map((k) =>
      `<td class="cell-number">${formatters[metricOptions[key][1]](metricValue(data.metrics.methods[k], key))}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function confusionTable() {
  const matrix = data.metrics.methods[state.matrix].confusion;
  const axes = Object.keys(verdictShort);
  return `<p class="note">Rows are benchmark labels. Columns are model predictions.</p>
    <div class="table-wrap matrix"><table><thead><tr><th scope="col">Benchmark label</th>${axes.map((label) => `<th scope="col">${verdictShort[label]}</th>`).join('')}</tr></thead>
    <tbody>${Object.entries(matrix).map(([gold, values]) => `<tr><th scope="row">${verdictShort[gold]}</th>${axes.map((label) =>
      `<td class="${label === gold ? 'hit' : ''}">${values[label]}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

const PAGE_SIZE = 8;

function caseRows() {
  const needle = state.filter.trim().toLowerCase();
  const matches = Object.entries(data.cases).filter(([id, row]) =>
    id.startsWith('test-') && (!state.gold || state.gold === row.gold_verdict) &&
    `${id} ${row.claim} ${row.target_doc_id} ${contractTitle(data.documents[row.target_doc_id])}`.toLowerCase().includes(needle));
  const start = state.page * PAGE_SIZE;
  const slice = matches.slice(start, start + PAGE_SIZE);
  return `<p class="field-note filter-count" role="status">${matches.length} matching ${matches.length === 1 ? 'claim' : 'claims'}</p>
    ${slice.length ? `<div class="table-wrap"><table class="case-table">
      <thead><tr><th scope="col">Claim</th><th scope="col">Benchmark</th><th scope="col">DebateRAG</th><th scope="col">Replay</th></tr></thead>
      <tbody>${slice.map(([id, row]) => `<tr><th scope="row" class="claim-cell">${html(row.claim)}<br><span class="field-note">${id.toUpperCase()} · ${row.target_doc_id.toUpperCase()}</span></th>
        <td>${badge(row.gold_verdict)}</td><td>${badge(statusOf(data.predictions[id].debate))}</td><td><button type="button" class="quiet" data-action="replay" data-value="${id}" aria-label="Replay ${id.toUpperCase()}" ${state.running ? 'disabled' : ''}>Open ${icon('arrow')}</button></td></tr>`).join('')}</tbody>
    </table></div>
    <div class="pages">
      <button type="button" class="quiet" data-action="case-page" data-value="-1" ${state.page === 0 ? 'disabled' : ''}>Previous</button>
      <span>Page ${state.page + 1} of ${Math.ceil(matches.length / PAGE_SIZE)}</span>
      <button type="button" class="quiet" data-action="case-page" data-value="1" ${start + PAGE_SIZE >= matches.length ? 'disabled' : ''}>Next</button>
    </div>` : '<p class="empty">No benchmark claims match these filters.</p>'}`;
}

function architecture() {
  return `${head('System architecture', 'Four agents, one verdict.', 'A bounded LangGraph workflow uses adversarial critique to test whether the selected contract supports a claim.')}
    <section class="card">
      <header class="card-head">${cardTitle('Debate pipeline', 'graph')}${btn('secondary', 'Graph source', 'download', 'download', 'compiled-graph.mmd')}</header>
      <div class="card-body">
        <div class="arch-flow" role="group" aria-label="Explore agent roles">${roles.map(([id, title, glyph, action]) =>
          `<button class="flow-button" type="button" data-action="stage" data-value="${id}" aria-pressed="${id === state.stage}"><span class="icon-tile">${icon(glyph)}</span><strong>${title}</strong><small>${action}</small></button>`).join('')}</div>
        <div id="stage-detail" class="stage-detail">${stageDetail()}</div>
        <div class="actions">${btn('primary', 'Replay two rounds', 'play', 'replay', data.development_id)}</div>
      </div>
    </section>
    <div class="bench-grid bench-section">
      <section class="card">
        <header class="card-head">${cardTitle('Retrieval and controls', 'search')}</header>
        <div class="card-body">
          <p class="note">Keyword search uses SQLite. Semantic search uses MiniLM embeddings with Chroma. Both retrieve only from the chosen contract and include original offsets with every passage.</p>
          <p class="note" style="margin-top:8px">Live runs let you select one or two debate rounds. A second round sees the first round’s arguments and assessment. The workflow stops when it reaches the selected round limit or retrieval returns no evidence.</p>
        </div>
      </section>
      <section class="card">
        <header class="card-head">${cardTitle('Verdict rubric', 'judge')}</header>
        <div class="card-body table-wrap">
          <table aria-label="Verdict rubric"><tbody>
            ${[['SUPPORTED', 'The contract entails the claim as stated.'], ['REFUTED', 'The contract contradicts the claim.'],
               ['CONDITIONAL', 'A material condition or exception limits the claim.'],
               ['INSUFFICIENT_INFORMATION', 'The supplied material does not establish the claim.']].map(([label, copy]) =>
                 `<tr><th scope="row">${badge(label)}</th><td>${copy}</td></tr>`).join('')}
          </tbody></table>
        </div>
      </section>
    </div>
    <section class="card bench-section">
      <header class="card-head">${cardTitle('About the research', 'info')}</header>
      <div class="card-body">
        <p class="note"><strong>Adversarial Multi-Agent Debate for Grounded Claim Verification and Policy Analysis</strong> · CS5004 Advanced Generative AI, FAST-NUCES Lahore.</p>
        <p class="note" style="margin-top:8px">Burhan Hadi Butt · Kinza Talaat · Hadiya Asif · Mubashra Mansoor</p>
        <p class="note" style="margin-top:8px">Corpus adapted from Koreeda and Manning’s ContractNLI. <a href="https://aclanthology.org/2021.findings-emnlp.164/" target="_blank" rel="noopener noreferrer">Read the dataset paper ↗</a></p>
      </div>
    </section>`;
}

function stageDetail() {
  const selected = roles.find(([id]) => id === state.stage);
  return callout(selected[1], `<p>${selected[4]}</p>`);
}

function corpus() {
  const total = Object.keys(data.documents).length;
  return `${head('ContractNLI corpus', 'Contract library', `Browse ${total} source agreements. The same text and offsets back the evidence shown in the Verification Lab.`)}
    <div class="corpus-grid">
      <section class="card">
        <header class="card-head">${cardTitle('Agreements', 'library')}</header>
        <div class="card-body">
          <input type="search" id="corpus-filter" aria-label="Search contracts" placeholder="Search titles or contract IDs" value="${html(state.corpusFilter)}">
          <div id="contract-results" style="margin-top:8px">${contractRows()}</div>
        </div>
      </section>
      <section class="card" id="contract-preview" aria-label="Contract preview">${contractPreview()}</section>
    </div>`;
}

function contractRows() {
  const needle = state.corpusFilter.trim().toLowerCase();
  const matches = Object.values(data.documents).filter((doc) => `${doc.id} ${contractTitle(doc)}`.toLowerCase().includes(needle));
  return `<p class="field-note filter-count" role="status">${matches.length} matching ${matches.length === 1 ? 'agreement' : 'agreements'}</p>
    <div class="contract-list">${matches.map((doc) => `<button type="button" class="contract-row" aria-pressed="${doc.id === state.doc}" data-action="contract" data-value="${doc.id}">
      ${icon('file')}<span><strong>${doc.id.toUpperCase()}</strong>${html(contractTitle(doc))}</span></button>`).join('')}</div>`;
}

function contractPreview() {
  const doc = data.documents[state.doc];
  return `<header class="card-head">${cardTitle(html(contractTitle(doc)), 'file')}</header>
    <div class="card-body"><div class="result-caption"><span class="result-meta">${doc.id.toUpperCase()} · ContractNLI</span>
      ${validSource(doc.url) ? `<a class="quiet" href="${html(doc.url)}" target="_blank" rel="noopener noreferrer">Original source ${icon('upRight')}</a>` : ''}</div>
      <pre class="source-text doc-view" tabindex="0" aria-label="Contract text">${html(doc.text)}</pre>
    </div>`;
}

function showDialog(title, content) {
  const dialog = $('details-dialog');
  $('dialog-content').innerHTML = `<header class="card-head"><h2 id="dialog-title">${html(title)}</h2>
    <form method="dialog"><button class="icon-button" type="submit" aria-label="Close detail" autofocus>${icon('close')}</button></form></header>
    <div class="card-body">${content}</div>`;
  dialog.showModal();
}

function openContract(id, chunk) {
  const doc = data.documents[id];
  if (!doc) return;
  let body = html(doc.text);
  if (chunk) {
    const characters = Array.from(doc.text);
    body = html(characters.slice(0, chunk.start).join('')) + `<mark id="source-highlight">${html(characters.slice(chunk.start, chunk.end).join(''))}</mark>` + html(characters.slice(chunk.end).join(''));
  }
  showDialog(contractTitle(doc), `<div class="result-caption"><span class="result-meta">${doc.id.toUpperCase()} · ContractNLI</span>
    ${validSource(doc.url) ? `<a class="quiet" href="${html(doc.url)}" target="_blank" rel="noopener noreferrer">Original source ${icon('upRight')}</a>` : ''}</div>
    <pre class="source-text doc-view" tabindex="0" aria-label="Contract text">${body}</pre>`);
  if (chunk) requestAnimationFrame(() => $('source-highlight')?.scrollIntoView({ block: 'center' }));
}

function download(name) {
  if (!Object.hasOwn(data.reports, name)) return;
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([data.reports[name]], { type: 'text/plain;charset=utf-8' }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}


function renderOutput(focus) {
  const output = $('output');
  if (!output) return;
  const focused = focus || (output.contains(document.activeElement) ? document.activeElement.id : '');
  output.innerHTML = outputPanel();
  if (focused) $(focused)?.focus({ preventScroll: true });
}

function renderClaim(focus) {
  const claim = $('claim-panel');
  if (!claim) return;
  claim.innerHTML = claimPanel();
  if (focus) claim.querySelector(focus)?.focus({ preventScroll: true });
}

function chooseTab(tab, focus = false) {
  state.tab = tab;
  state.activeEvidence = '';
  renderOutput(focus ? `tab-${tab}` : undefined);
}

function handleAction(event) {
  const control = event.target.closest('[data-action]');
  if (!control || control.disabled) return;
  const { action, value } = control.dataset;
  switch (action) {
    case 'mode':
      state.mode = value;
      renderClaim(`[data-value="${value}"]`);
      document.querySelectorAll('.quick-case').forEach((button) => button.setAttribute('aria-pressed',
        state.mode === 'recorded' && state.output?.caseId === button.dataset.value));
      break;
    case 'replay':
      replay(value);
      if ($('tab-verdict')) $('tab-verdict').focus({ preventScroll: true });
      break;
    case 'tab':
      chooseTab(value, true);
      break;
    case 'citation': {
      state.tab = 'evidence';
      state.activeEvidence = value;
      renderOutput();
      const evidence = $(`evidence-${value}`);
      evidence?.querySelector('summary').focus({ preventScroll: true });
      evidence?.scrollIntoView({ block: 'nearest' });
      break;
    }
    case 'reference': {
      const item = data.cases[value];
      showDialog(`Benchmark reference · ${value.toUpperCase()}`, `${badge(item.gold_verdict)}
        <p class="transcript-text" style="margin-top:10px">${html(item.gold_rationale)}</p>
        ${item.gold_evidence.map((span) => `<blockquote class="source-text">${html(span.text)}</blockquote>`).join('')}`);
      break;
    }
    case 'document':
      openContract(value);
      break;
    case 'passage': {
      const row = state.output.rows[state.output.primary];
      const chunk = row.evidence.find((hit) => hit.chunk.chunk_id === value)?.chunk;
      if (chunk) openContract(chunk.doc_id, chunk);
      break;
    }
    case 'contract':
      state.doc = value;
      $('contract-preview').innerHTML = contractPreview();
      $('contract-results').querySelectorAll('[data-action="contract"]').forEach((button) =>
        button.setAttribute('aria-pressed', button.dataset.value === value));
      break;
    case 'stage':
      state.stage = value;
      $('stage-detail').innerHTML = stageDetail();
      document.querySelectorAll('.flow-button').forEach((button) => button.setAttribute('aria-pressed', button.dataset.value === value));
      announce(`${roles.find(([id]) => id === value)[1]} details shown.`);
      break;
    case 'case-page':
      state.page += Number(value);
      $('case-results').innerHTML = caseRows();
      ($('case-results').querySelector(`[data-value="${value}"]:not(:disabled)`) ??
        $('case-results').querySelector('.pages button:not(:disabled)'))?.focus();
      break;
    case 'download':
      download(value);
      break;
    case 'report':
      showDialog('Benchmark failure analysis', `${btn('secondary', 'Download analysis', 'download', 'download', value)}
        <pre class="source-text doc-view" tabindex="0" aria-label="Failure analysis">${html(data.reports[value])}</pre>`);
      break;
  }
}

function bindFormFields(event) {
  const { id, value } = event.target;
  if (event.type === 'input') {
    if (id === 'claim-input') state.draft.claim = value;
    if (id === 'top-k') state.draft.top_k = value === '' ? '' : Number(value);
    if (id === 'case-filter') {
      state.filter = value;
      state.page = 0;
      $('case-results').innerHTML = caseRows();
    }
    if (id === 'corpus-filter') {
      state.corpusFilter = value;
      $('contract-results').innerHTML = contractRows();
    }
    return;
  }
  switch (id) {
    case 'case-select':
      state.caseId = value;
      renderClaim('#case-select');
      break;
    case 'doc-select':
      state.draft.doc_id = value;
      break;
    case 'method-select':
      state.draft.method = value;
      renderClaim('#method-select');
      break;
    case 'backend-select':
      state.draft.backend = value;
      break;
    case 'rounds-select':
      state.draft.rounds = Number(value);
      break;
    case 'metric-select':
      state.metric = value;
      $('chart-body').innerHTML = metricChart();
      break;
    case 'matrix-select':
      state.matrix = value;
      $('matrix-body').innerHTML = confusionTable();
      break;
    case 'gold-filter':
      state.gold = value;
      state.page = 0;
      $('case-results').innerHTML = caseRows();
      break;
  }
}

function handleTabKeys(event) {
  const tab = event.target.closest('[role="tab"]');
  if (!tab || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
  event.preventDefault();
  const tabs = [...tab.parentElement.querySelectorAll('[role="tab"]')];
  const offset = event.key === 'ArrowLeft' ? -1 : 1;
  let position = (tabs.indexOf(tab) + offset + tabs.length) % tabs.length;
  if (event.key === 'Home') position = 0;
  if (event.key === 'End') position = tabs.length - 1;
  chooseTab(tabs[position].dataset.value, true);
}

function processEvent(event) {
  if (event.type === 'result') {
    state.output.rows[event.method] = event.value;
  } else if (event.type === 'progress') {
    const { stage, round, method, evidence_count } = event;
    state.progress = ({
      started: `Running ${methods[method]}…`,
      retriever: `Retriever completed · ${evidence_count} passages`,
      pro: `Round ${round} · Pro argument ready`,
      con: `Round ${round} · Con argument ready`,
      judge: `Round ${round} · Judge assessment ready`,
    })[stage] ?? 'Verifying…';
    announce(state.progress);
  }
  renderOutput();
}

async function runLive() {
  if (state.running || !data.runtime.ready) return;
  const payload = { ...state.draft, claim: state.draft.claim.trim() };
  if (payload.method === 'zero-shot') payload.top_k = 5;
  if (!payload.claim) {
    $('claim-input').setCustomValidity('Enter a nonempty claim.');
    $('claim-input').reportValidity();
    $('claim-input').addEventListener('input', (event) => event.target.setCustomValidity(''), { once: true });
    return;
  }
  state.error = '';
  state.progress = '';
  state.running = true;
  state.tab = 'verdict';
  state.activeEvidence = '';
  state.output = { origin: 'live', rows: {}, primary: payload.method === 'all' ? 'debate' : payload.method,
                   claim: payload.claim, docId: payload.doc_id };
  renderClaim();
  renderOutput();
  document.querySelectorAll('.quick-case').forEach((button) => { button.disabled = true; });
  announce('Live verification started.');
  try {
    const response = await fetch('/api/verify', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    if (!response.ok) {
      const problem = await response.json();
      throw new Error(problem.error ?? 'Live verification could not start.');
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finished = false;
    const consume = (line) => {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.type === 'done') finished = true;
      else processEvent(event);
    };
    while (!finished) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      lines.forEach(consume);
    }
    consume(buffer + decoder.decode());
    if (!finished) throw new Error('The live connection ended before every result was received.');
    const row = state.output.rows[state.output.primary];
    announce(`Live verification finished. ${verdicts[statusOf(row)] ?? ''}.`);
  } catch (error) {
    state.error = `${error.message} You can replay a recorded benchmark case.`;
    announce(state.error);
  } finally {
    state.running = false;
    renderClaim();
    renderOutput();
    document.querySelectorAll('.quick-case').forEach((button) => { button.disabled = false; });
    document.querySelectorAll('.case-table [data-action="replay"]').forEach((button) => { button.disabled = false; });
  }
}

async function init() {
  try {
    const embedded = $('showcase-data');
    if (embedded) {
      data = JSON.parse(embedded.textContent);
    } else {
      const response = await fetch('/api/showcase');
      if (!response.ok) throw new Error('Showcase data could not be loaded.');
      data = await response.json();
    }
    const runtime = $('runtime-badge');
    runtime.classList.toggle('ready', data.runtime.ready);
    runtime.title = data.runtime.ready ? data.runtime.model : (data.runtime.message ?? 'Standalone benchmark replay');
    runtime.innerHTML = `<b aria-hidden="true"></b>${data.runtime.ready ? 'Live' : data.runtime.offline ? 'Offline showcase' : 'Replay available'}`;
    const item = data.cases[state.caseId];
    state.output = { origin: 'recorded', caseId: state.caseId, claim: item.claim, docId: item.target_doc_id,
                     primary: 'debate', rows: data.predictions[state.caseId] };
    state.draft.claim = item.claim;
    state.draft.doc_id = item.target_doc_id;
    updatePage();
    window.addEventListener('hashchange', updatePage);
    document.addEventListener('click', handleAction);
    document.addEventListener('input', bindFormFields);
    document.addEventListener('change', bindFormFields);
    document.addEventListener('keydown', handleTabKeys);
    document.addEventListener('submit', (event) => {
      if (event.target.id !== 'claim-form') return;
      event.preventDefault();
      if (state.mode === 'recorded') {
        replay(state.caseId);
        $('tab-verdict')?.focus({ preventScroll: true });
      } else {
        void runLive();
      }
    });
  } catch (error) {
    $('view').innerHTML = `<p class="error" role="alert">${html(error.message)} Open the standalone showcase or launch the local app.</p>`;
    $('runtime-badge').textContent = 'Showcase unavailable';
  }
}

void init();
