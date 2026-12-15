/**
 * Temperature & Sampling Simulator: browser UI.
 * Logic lives in js/core.js (TSCore), data in js/data.js (TSData),
 * the Ollama client in js/ollama.js (TSOllama).
 */
(function () {
  "use strict";
  const C = window.TSCore, D = window.TSData, OL = window.TSOllama;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const pct = (p) => (p >= 0.995 ? "100%" : p >= 0.1 ? Math.round(p * 100) + "%" : p >= 0.001 ? (p * 100).toFixed(1) + "%" : p > 0 ? "<0.1%" : "0%");
  const num = (v, d = 2) => v.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
  const WORDS = D.NEXT_WORD.candidates.map((c) => c[0]);
  const LOGITS = D.NEXT_WORD.candidates.map((c) => c[1]);
  const drawRng = C.rng((Date.now() ^ 0x5eed) >>> 0);

  /* ------------------------------------------------------------------ */
  /* Shared bar chart                                                    */
  /* ------------------------------------------------------------------ */
  /**
   * @param rows [{word, prob, ghost?, cut?, picked?, seen?, title?}]
   * Bar length = probability (100% = full width). Ghost = dashed marker.
   * seen = share of actual draws (thin black line under the bar).
   */
  function bars(rows) {
    return rows.map((r) => {
      return `<div class="b${r.cut ? " cut" : ""}${r.picked ? " picked" : ""}" title="${esc(r.title || "")}">` +
        `<span class="w">${esc(r.word)}</span>` +
        `<span class="tr"><span class="fill" style="width:${(r.prob * 100).toFixed(2)}%"></span>` +
        (r.ghost !== undefined ? `<span class="ghost" style="width:${(r.ghost * 100).toFixed(2)}%"></span>` : "") +
        (r.seen !== undefined ? `<span class="seen" style="width:${(r.seen * 100).toFixed(2)}%"></span>` : "") + `</span>` +
        `<span class="pv">${r.cut ? "cut" : pct(r.prob)}</span></div>`;
    }).join("");
  }

  /* ------------------------------------------------------------------ */
  /* Hero: temperature                                                   */
  /* ------------------------------------------------------------------ */
  const hero = { hits: WORDS.map(() => 0), draws: 0, picked: -1 };
  const T = () => +$("temp").value;
  $("heroPrompt").textContent = D.NEXT_WORD.prompt;
  const PRESETS = [[0, "0 (greedy)"], [0.2, "0.2"], [0.8, "0.8 (Ollama default)"], [1, "1"], [1.5, "1.5"], [2, "2"]];
  $("tempPresets").innerHTML = PRESETS.map(([v, l]) => `<button type="button" data-t="${v}">${l}</button>`).join("");

  function renderHero() {
    const t = T();
    $("tempO").textContent = t.toFixed(2).replace(/0$/, "").replace(/\.$/, "");
    const probs = C.softmax(LOGITS, t);
    const own = C.softmax(LOGITS, 1);
    const top = probs[0];
    $("heroTitle").textContent = t === 0
      ? `At temperature 0, “${WORDS[0]}” wins every time.`
      : `At temperature ${$("tempO").textContent}, “${WORDS[0]}” wins ${pct(top)} of the time.`;
    const tail = probs.slice(-4).reduce((a, b) => a + b, 0);
    $("heroNums").innerHTML = [
      ["Chance of the top word", pct(top)],
      ["Effective choices", num(C.effectiveChoices(probs), 1)],
      ["Chance of a silly word (moon, piano, banana, volcano)", pct(tail)],
      ["In 100 words, silly ones", "≈ " + num(tail * 100, tail * 100 < 1 ? 1 : 0)],
    ].map(([k, v]) => `<div><b>${v}</b>${k}</div>`).join("");
    $("heroBars").innerHTML = bars(WORDS.map((w, i) => ({
      word: w, prob: probs[i], ghost: own[i], picked: i === hero.picked, seen: hero.draws ? hero.hits[i] / hero.draws : undefined,
      title: `${w}: ${pct(probs[i])} at T=${t} (model's own odds: ${pct(own[i])})${hero.hits[i] ? `, drawn ${hero.hits[i]} times` : ""}`,
    })));
    $("heroBlank").textContent = hero.picked >= 0 ? WORDS[hero.picked] : "____";
    renderMath();
    renderCut();
  }

  function draw(n) {
    const probs = C.softmax(LOGITS, T());
    for (let i = 0; i < n; i++) { hero.picked = C.sample(probs, drawRng); hero.hits[hero.picked]++; hero.draws++; }
    const ranked = WORDS.map((w, i) => [w, hero.hits[i]]).filter((x) => x[1]).sort((a, b) => b[1] - a[1]);
    $("drawNote").textContent = `${hero.draws} draw${hero.draws > 1 ? "s" : ""} so far: ` + ranked.slice(0, 6).map(([w, c]) => `${w} ${c}`).join(", ") + (ranked.length > 6 ? "…" : "");
    renderHero();
  }
  $("temp").addEventListener("input", renderHero);
  $("tempPresets").addEventListener("click", (e) => { const b = e.target.closest("button[data-t]"); if (b) { $("temp").value = b.dataset.t; renderHero(); } });
  $("draw1").addEventListener("click", () => draw(1));
  $("draw100").addEventListener("click", () => draw(100));
  $("drawReset").addEventListener("click", () => { hero.hits = WORDS.map(() => 0); hero.draws = 0; hero.picked = -1; $("drawNote").textContent = ""; renderHero(); });

  /* ------------------------------------------------------------------ */
  /* The math table                                                      */
  /* ------------------------------------------------------------------ */
  function renderMath() {
    const t = T();
    if (t === 0) {
      $("mathTable").innerHTML = "";
      $("mathNote").innerHTML = "At temperature 0 you can't divide by the temperature, so models simply take the highest logit (<b>greedy decoding</b>): “mat”, every time. Move the slider above 0 to see the steps.";
      return;
    }
    const steps = C.softmaxSteps(LOGITS, t);
    const sumExp = steps.reduce((a, s) => a + s.exp, 0);
    $("mathTable").innerHTML = `<thead><tr><th>Word</th><th>Logit</th><th>Logit ÷ ${t}</th><th>e<sup>…</sup> (relative)</th><th>Probability</th></tr></thead><tbody>` +
      steps.map((s, i) => `<tr><td>${esc(WORDS[i])}</td><td>${num(s.logit, 1)}</td><td>${num(s.scaled, 2)}</td>` +
        `<td>${s.exp >= 0.001 ? num(s.exp, 3) : s.exp.toExponential(1)}</td>` +
        `<td class="pb"><span class="pbar" style="width:${(s.prob * 120).toFixed(1)}px"></span>${pct(s.prob)}</td></tr>`).join("") + "</tbody>";
    const gap = LOGITS[0] - LOGITS[1];
    $("mathNote").innerHTML = `The e<sup>…</sup> column is shown relative to the top word (we subtract the largest value first, the usual trick to avoid huge numbers). ` +
      `Their total is ${num(sumExp, 3)}, and each probability is its value ÷ that total. “${WORDS[0]}” and “${WORDS[1]}” are ${gap} logits apart, ` +
      `so “${WORDS[0]}” is e<sup>${gap}÷${t}</sup> = ${num(Math.exp(gap / t), 1)}× as likely. A lower temperature makes that gap count for more.`;
  }

  /* ------------------------------------------------------------------ */
  /* Cutting the tail                                                    */
  /* ------------------------------------------------------------------ */
  const CUT_PRESETS = [
    ["Off", { k: 0, p: 1, m: 0 }], ["Ollama defaults (top-k 40, top-p 0.9)", { k: 40, p: 0.9, m: 0 }],
    ["Top-k 3", { k: 3, p: 1, m: 0 }], ["Top-p 0.9", { k: 0, p: 0.9, m: 0 }], ["Min-p 0.1", { k: 0, p: 1, m: 0.1 }],
  ];
  $("cutPresets").innerHTML = CUT_PRESETS.map(([l], i) => `<button type="button" data-cp="${i}">${l}</button>`).join("");
  function renderCut() {
    const t = T(), k = +$("topK").value, p = +$("topP").value, m = +$("minP").value, ord = $("cutOrder").value;
    $("topKO").textContent = k ? k : "off";
    $("topPO").textContent = p >= 1 ? "off" : p.toFixed(2);
    $("minPO").textContent = m > 0 ? m.toFixed(2) : "off";
    $("cutTemp").textContent = $("tempO").textContent;
    const r = C.samplerChain(LOGITS, { temperature: t, topK: k, topP: p, minP: m, order: ord });
    $("orderNote").textContent = ord === "temp-last"
      ? "Ollama's order: top-k, top-p and min-p cut using the model's own odds, then temperature reshapes what's left. A high temperature can't sneak silly words back in."
      : "Hugging Face's order: temperature first, then the cuts. A high temperature flattens the odds before cutting, so more words survive.";
    $("cutBars").innerHTML = bars(WORDS.map((w, i) => ({
      word: w, prob: r.probs[i], ghost: r.base[i], cut: !r.kept[i],
      title: `${w}: ${r.kept[i] ? pct(r.probs[i]) + " after cutting" : "cut"} (before: ${pct(r.base[i])})`,
    })));
    const notes = [];
    if (k > 0) notes.push(k >= WORDS.length ? `Top-k ${k} keeps everything here: there are only ${WORDS.length} words. Real models have 100,000+.` : `Top-k keeps the ${k} most likely words, whatever their odds.`);
    if (p < 1) notes.push(`Top-p keeps the top words until they add up to ${Math.round(p * 100)}%.`);
    if (m > 0) notes.push(`Min-p drops words under ${Math.round(m * 100)}% of the top word's chance (${pct((ord === "temp-last" ? C.softmax(LOGITS, 1)[0] : r.base[0]) * m)} right now).`);
    if (!notes.length) notes.push("Nothing is cut. Every word can still be drawn, even “volcano”.");
    $("cutVerdict").innerHTML = `${r.keptCount} of ${WORDS.length} words can still be drawn. “${WORDS[0]}”: ${pct(r.probs[0])}.` +
      `<small>${notes.join(" ")} Dashed lines show the chances before cutting.</small>`;
  }
  for (const id of ["topK", "topP", "minP"]) $(id).addEventListener("input", renderCut);
  $("cutOrder").addEventListener("change", renderCut);
  $("cutPresets").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-cp]");
    if (!b) return;
    const s = CUT_PRESETS[+b.dataset.cp][1];
    $("topK").value = Math.min(s.k, 14); $("topP").value = s.p; $("minP").value = s.m;
    renderCut();
    if (s.k > 14) $("topKO").textContent = String(s.k);
  });

  /* ------------------------------------------------------------------ */
  /* Writer: tiny language model                                         */
  /* ------------------------------------------------------------------ */
  const LM = C.trainLM(D.STORY);
  $("wPromptPick").innerHTML = `<option value="">Example starts…</option>` + D.PROMPTS.map((p) => `<option>${esc(p)}</option>`).join("");
  const wSettings = () => ({
    temperature: +$("wTemp").value, topP: +$("wTopP").value, repeatPenalty: +$("wRep").value,
    length: +$("wLen").value, seed: Math.max(0, Math.floor(+$("wSeed").value || 0)),
  });

  function genCard(label, prompt, s) {
    const steps = C.generate(LM, prompt, s);
    const words = steps.map((x) => x.word);
    const all = C.detokenize(C.tokenize(prompt).concat(words));
    const promptLen = C.detokenize(C.tokenize(prompt)).length;
    // re-split the generated part so each word keeps its own span
    let html = `<span class="p">${esc(all.slice(0, promptLen))}</span>`;
    let cap = /[.!?]$/.test(C.tokenize(prompt).slice(-1)[0] || ".");
    steps.forEach((st) => {
      const punct = /^[.,!?]$/.test(st.word);
      const shown = cap && !punct ? st.word[0].toUpperCase() + st.word.slice(1) : st.word;
      if (!punct) cap = false;
      if (/[.!?]/.test(st.word)) cap = true;
      const cls = st.prob >= 0.5 ? "hi" : st.prob >= 0.15 ? "mid" : "lo";
      const alts = st.top.map(([w, p]) => `${w} ${pct(p)}`).join(", ");
      html += (punct ? "" : " ") + `<span class="lk ${cls}" title="Chosen with ${pct(st.prob)} (rank ${st.rank} of ${st.choices} allowed). Top options: ${esc(alts)}">${esc(shown)}</span>`;
    });
    const d2 = C.distinct2(words), avg = C.avgModelProb(LM, prompt, words);
    return `<div class="gen"><div class="hd"><b>${esc(label)}</b><span>seed ${s.seed}</span></div>${html}` +
      `<div class="genstats">Variety ${Math.round(d2 * 100)}% unique word pairs · sense ${pct(avg)} average probability</div></div>`;
  }

  function wLabels() {
    $("wTempO").textContent = (+$("wTemp").value).toFixed(2);
    $("wTopPO").textContent = +$("wTopP").value >= 1 ? "off" : (+$("wTopP").value).toFixed(2);
    $("wRepO").textContent = +$("wRep").value > 1 ? (+$("wRep").value).toFixed(2) : "off";
    $("wLenO").textContent = $("wLen").value;
  }
  function wGenerate() {
    wLabels();
    const s = wSettings();
    $("wOut").innerHTML = genCard(`Temperature ${s.temperature}${s.topP < 1 ? `, top-p ${s.topP}` : ""}${s.repeatPenalty > 1 ? `, repetition penalty ${s.repeatPenalty}` : ""}`, $("wPrompt").value, s);
    drawTrade();
  }
  function wCompare() {
    wLabels();
    const s = wSettings();
    $("wOut").innerHTML = [[0, "Temperature 0 (greedy)"], [0.8, "Temperature 0.8"], [1.6, "Temperature 1.6"]]
      .map(([t, l]) => genCard(l, $("wPrompt").value, { ...s, temperature: t })).join("");
  }
  let wTimer = null;
  const wSoon = () => { clearTimeout(wTimer); wTimer = setTimeout(wGenerate, 120); };
  for (const id of ["wTemp", "wTopP", "wRep", "wLen", "wSeed"]) $(id).addEventListener("input", wSoon);
  $("wPrompt").addEventListener("input", () => { wSoon(); tradeSoon(); });
  $("wPromptPick").addEventListener("change", (e) => { if (e.target.value) { $("wPrompt").value = e.target.value; wGenerate(); tradeSoon(); } });
  $("wDice").addEventListener("click", () => { $("wSeed").value = Math.floor(Math.random() * 100000); wGenerate(); });
  $("wGo").addEventListener("click", wGenerate);
  $("wCompare").addEventListener("click", wCompare);

  /* ------------------------------------------------------------------ */
  /* Trade-off chart                                                     */
  /* ------------------------------------------------------------------ */
  const sweepCache = new Map();
  function sweepFor(prompt) {
    const key = C.tokenize(prompt).join(" ");
    if (!sweepCache.has(key)) sweepCache.set(key, C.temperatureSweep(LM, prompt));
    return sweepCache.get(key);
  }
  function drawTrade() {
    const svg = $("tradeChart");
    const W = svg.clientWidth || 700, H = 300, L = 48, R = 20, Tp = 16, B = 40;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const pts = sweepFor($("wPrompt").value);
    const tmax = 2;
    const x = (t) => L + (t / tmax) * (W - L - R);
    const y = (v) => Tp + (1 - v) * (H - Tp - B);
    let g = "";
    for (const v of [0, 0.25, 0.5, 0.75, 1]) g += `<line class="gl" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text class="tx" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${Math.round(v * 100)}%</text>`;
    for (const t of [0, 0.5, 1, 1.5, 2]) g += `<text class="tx" x="${x(t)}" y="${H - 20}" text-anchor="middle">${t}</text>`;
    g += `<text class="tx" x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle">temperature</text>`;
    const line = (key) => pts.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p[key]).toFixed(1)}`).join("");
    g += `<path class="lv" d="${line("variety")}"/><path class="ls" d="${line("sense")}"/>`;
    pts.forEach((p) => { g += `<circle class="pt" cx="${x(p.t)}" cy="${y(p.variety)}" r="4" fill="var(--ac)"/><circle class="pt" cx="${x(p.t)}" cy="${y(p.sense)}" r="4" fill="var(--ink)"/>`; });
    const ct = +$("wTemp").value;
    g += `<line class="cur" x1="${x(ct)}" x2="${x(ct)}" y1="${Tp}" y2="${H - B}"/><text class="tx" x="${x(ct) + 6}" y="${Tp + 12}">you: ${ct}</text>`;
    svg.innerHTML = g;
  }
  let tradeTimer = null;
  const tradeSoon = () => { clearTimeout(tradeTimer); tradeTimer = setTimeout(drawTrade, 250); };
  const tradeResize = new ResizeObserver(() => drawTrade());
  tradeResize.observe($("tradeChart"));

  /* ------------------------------------------------------------------ */
  /* Ollama                                                              */
  /* ------------------------------------------------------------------ */
  const origin = location.origin;
  const isLocalPage = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin);
  const isFilePage = location.protocol === "file:";
  let olClient = null, olLast = null;

  const OS_TABS = [["linux", "Linux"], ["mac", "macOS"], ["windows", "Windows"], ["once", "Just this once"]];
  let olOs = /Win/i.test(navigator.platform) ? "windows" : /Mac/i.test(navigator.platform) ? "mac" : "linux";
  const olCmds = OL.originCommands(isFilePage ? "*" : origin);
  if (isLocalPage) {
    $("olOriginNote").innerHTML = `You opened this page from <b>${esc(origin)}</b>, which Ollama allows by default. <b>Skip this step.</b>`;
    $("olCmdBox").hidden = true;
  } else if (isFilePage) {
    $("olOriginNote").innerHTML = `Easiest: serve this folder with <code>python3 -m http.server 8000</code> and open <code>http://localhost:8000</code>, which Ollama allows by default. Or allow all pages (less safe):`;
  } else {
    $("olOriginNote").innerHTML = `Tell Ollama to accept requests from <b>${esc(origin)}</b> (only this site, not every website):`;
  }
  function renderOsTabs() {
    $("olTabs").innerHTML = OS_TABS.map(([k, label]) => `<button type="button" role="tab" data-os="${k}" class="${k === olOs ? "on" : ""}" aria-selected="${k === olOs}">${label}</button>`).join("");
    $("olCmd").textContent = olCmds[olOs];
  }
  renderOsTabs();
  $("olTabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-os]"); if (b) { olOs = b.dataset.os; renderOsTabs(); } });
  $("olCopy").addEventListener("click", () => {
    const done = (ok) => { $("olCopy").textContent = ok ? "Copied" : "Select and copy it"; setTimeout(() => ($("olCopy").textContent = "Copy"), 1600); };
    try { navigator.clipboard.writeText($("olCmd").textContent).then(() => done(true), () => done(false)); } catch (e) { done(false); }
  });

  function olError(err) {
    const url = esc(OL.normalizeUrl($("olUrl").value));
    if (err && err.code === "NO_LOGPROBS") return `${esc(err.message)} (Generating samples still works.)`;
    if (err && err.status === 403) return `Ollama refused this page (HTTP 403). Do step 3 so it accepts <b>${esc(origin)}</b>, then restart Ollama.`;
    if (err && err.status) return `Ollama answered with an error: ${esc(err.message)}`;
    return `Couldn't reach Ollama at <b>${url}</b>. Check that:<ul>` +
      `<li>Ollama is running: open <a href="${url}" target="_blank" rel="noopener">${url}</a> in a new tab. It should say "Ollama is running".</li>` +
      (isLocalPage ? "" : `<li>this page is allowed (step 3), and you restarted Ollama afterwards.</li>`) + `</ul>`;
  }

  async function olConnect() {
    $("olConnect").disabled = true;
    $("olStatus").textContent = "Connecting…";
    $("olReady").hidden = true;
    try {
      olClient = OL.createClient({ baseUrl: $("olUrl").value });
      const [version, models] = await Promise.all([olClient.version(), olClient.listModels()]);
      if (!models.length) { $("olStatus").innerHTML = `Connected to Ollama ${esc(version)}, but no models are installed yet. Run <code>ollama pull llama3.2:1b</code>, then connect again.`; return; }
      $("olStatus").innerHTML = `<b>Connected</b> to Ollama ${esc(version)} with ${models.length} model${models.length > 1 ? "s" : ""}.`;
      $("olModel").innerHTML = models.map((m) => `<option value="${esc(m.name)}">${esc(m.name)}${m.size ? ` (${(m.size / 1e9).toFixed(1)} GB)` : ""}</option>`).join("");
      $("olReady").hidden = false;
    } catch (err) {
      $("olStatus").innerHTML = olError(err);
    } finally {
      $("olConnect").disabled = false;
    }
  }

  const olSettings = () => ({
    temperature: Math.max(0, +$("olTemp").value || 0), topK: Math.max(0, Math.floor(+$("olTopK").value || 0)),
    topP: Math.min(1, Math.max(0, +$("olTopP").value || 1)), minP: Math.min(1, Math.max(0, +$("olMinP").value || 0)),
    seed: Math.floor(+$("olSeed").value || 0), numPredict: Math.min(200, Math.max(5, Math.floor(+$("olLen").value || 40))),
  });
  const olOpts = () => ({ raw: !$("olChat").checked });
  const showTok = (t) => (t.startsWith(" ") ? "·" + t.slice(1) : t).replace(/\n/g, "↵") || "(empty)";

  async function olBusy(label, work) {
    const ids = ["olProbs", "olGen", "olSweep", "olConnect", "olModel"];
    ids.forEach((id) => ($(id).disabled = true));
    $("olOut").innerHTML = `<p class="mute">${label}… The first run also loads the model, which can take a while.</p>`;
    try { await work($("olModel").value); }
    catch (err) { $("olOut").innerHTML = `<p>${olError(err)}</p>`; }
    finally { ids.forEach((id) => ($(id).disabled = false)); }
  }

  function renderOlProbs() {
    if (!olLast) return;
    const s = olSettings();
    const logits = olLast.list.map((t) => t.logprob);
    // Ollama (llama.cpp) cuts first and applies temperature last
    const r = C.samplerChain(logits, { temperature: s.temperature, topK: s.topK, topP: s.topP, minP: s.minP, order: "temp-last" });
    const own = C.softmax(logits, 1);
    $("olOut").innerHTML = `<p class="olhead">${esc(olLast.model)}'s top ${olLast.list.length} next tokens</p>` +
      `<p class="small mute">After “${esc(olLast.prompt.slice(-60))}”. Bars use your settings above (temperature ${s.temperature}${s.topK ? `, top-k ${s.topK}` : ""}${s.topP < 1 ? `, top-p ${s.topP}` : ""}${s.minP ? `, min-p ${s.minP}` : ""}); dashed lines are the model's own odds. Applied in Ollama's order: cut first, then temperature. Change a setting to see the bars move, with no new request needed.</p>` +
      `<div class="bars">${bars(olLast.list.map((t, i) => ({ word: showTok(t.token), prob: r.probs[i], ghost: own[i], cut: !r.kept[i], title: `${t.token}: model ${pct(t.prob)}` })))}</div>` +
      `<p class="small mute">· marks a leading space. Shares are re-scaled over these top ${olLast.list.length} tokens, which hold ${pct(olLast.list.reduce((a, t) => a + t.prob, 0))} of the model's probability.</p>`;
  }

  const olProbs = (model) => olClient.nextTokenProbs(model, $("olPrompt").value, 20, olOpts())
    .then((list) => { olLast = { model, prompt: $("olPrompt").value, list }; renderOlProbs(); });

  async function olSamples(model, variants) {
    const out = [];
    for (const v of variants) {
      const r = await olClient.generate(model, $("olPrompt").value, v.s, olOpts());
      out.push(`<div class="gen"><div class="hd"><b>${esc(v.label)}</b><span>seed ${v.s.seed}</span></div><span class="p">${esc($("olPrompt").value)}</span>${esc(r.text)}</div>`);
      $("olOut").innerHTML = out.join("") + (out.length < variants.length ? `<p class="mute">Generating ${out.length + 1} of ${variants.length}…</p>` : "");
    }
  }

  $("olConnect").addEventListener("click", olConnect);
  $("olUrl").addEventListener("keydown", (e) => { if (e.key === "Enter") olConnect(); });
  $("olProbs").addEventListener("click", () => olBusy("Asking for the next-token probabilities", olProbs));
  $("olGen").addEventListener("click", () => olBusy("Generating 3 samples", (m) => {
    const s = olSettings();
    return olSamples(m, [0, 1, 2].map((i) => ({ label: `Sample ${i + 1}: temperature ${s.temperature}`, s: { ...s, seed: s.seed + i } })));
  }));
  $("olSweep").addEventListener("click", () => olBusy("Generating at 3 temperatures", (m) => {
    const s = olSettings();
    return olSamples(m, [0, 0.8, 1.6].map((t) => ({ label: `Temperature ${t}${t === 0 ? " (greedy)" : ""}`, s: { ...s, temperature: t } })));
  }));
  for (const id of ["olTemp", "olTopK", "olTopP", "olMinP"]) $(id).addEventListener("input", () => { if (olLast && $("olOut").querySelector(".bars")) renderOlProbs(); });

  /* ------------------------------------------------------------------ */
  /* Quiz + glossary                                                     */
  /* ------------------------------------------------------------------ */
  const QUIZ = [
    { q: "What does raising the temperature do?",
      a: ["Gives unlikely words a bigger chance", "Makes the model smarter", "Makes answers shorter", "Uses a bigger vocabulary"], c: 0,
      why: "Higher temperature flattens the odds: the top word loses share and the tail gains it." },
    { q: "What happens at temperature 0?",
      a: ["The model always picks the most likely word", "The model picks words completely at random", "The model stops writing", "Only the seed decides the words"], c: 0,
      why: "That's greedy decoding: no randomness, so the same prompt gives the same text, and it can get stuck in loops." },
    { q: "With top-p = 0.9, which words can be drawn?",
      a: ["The fewest top words that add up to at least 90%", "Words with at least 90% chance", "The top 90 words", "90% of all words"], c: 0,
      why: "Top-p (nucleus sampling) keeps adding words from the top until their probabilities reach p." },
    { q: "Why fix the seed when testing prompts?",
      a: ["So reruns give exactly the same text, and only your change matters", "It makes the model more accurate", "It lowers the temperature", "It's required by Ollama"], c: 0,
      why: "The seed fixes the random draws. Same seed + same settings + same model = same output." },
    { q: "Min-p is 0.1 and the top word has a 60% chance. Which words are cut?",
      a: ["Words below 6%", "Words below 10%", "Words below 60%", "Only the bottom 10% of words"], c: 0,
      why: "Min-p scales with confidence: 0.1 × 60% = 6%. When the model is unsure, the bar drops and more words stay." },
  ];
  const order = (n, seed) => Array.from({ length: n }, (_, i) => i).sort((a, b) => Math.sin(seed * 7 + a * 3) - Math.sin(seed * 7 + b * 3));
  let score = 0, answered = 0;
  $("quiz").innerHTML = QUIZ.map((item, qi) =>
    `<li><p>${item.q}</p><div class="opts">${order(item.a.length, qi + 1).map((ai) =>
      `<button type="button" data-q="${qi}" data-a="${ai}">${item.a[ai]}</button>`).join("")}</div><div class="whyq" id="why${qi}"></div></li>`).join("");
  $("quiz").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const qi = +b.dataset.q, ai = +b.dataset.a, item = QUIZ[qi], group = b.parentElement;
    if (group.dataset.done) return;
    group.dataset.done = "1";
    answered++;
    if (ai === item.c) score++;
    group.querySelectorAll("button").forEach((o) => {
      o.disabled = true;
      if (+o.dataset.a === item.c) o.classList.add("right");
      else if (o === b) o.classList.add("wrong");
    });
    $("why" + qi).textContent = (ai === item.c ? "Correct. " : "Not quite. ") + item.why;
    $("score").textContent = `Score: ${score} / ${answered}` + (answered === QUIZ.length ? (score === QUIZ.length ? ". Perfect!" : ". Reload the page to try again.") : "");
  });

  const GLOSSARY = [
    ["Token", "A piece of text the model reads or writes: a word, part of a word, or punctuation."],
    ["Logit", "The raw score a model gives each possible next token. Higher means more likely; the numbers aren't probabilities yet."],
    ["Softmax", "Turns logits into probabilities that add up to 100%: e^(logit ÷ temperature), divided by the total."],
    ["Temperature", "Divides the logits before softmax. Below 1 sharpens the odds, above 1 flattens them, 0 means always take the top token."],
    ["Greedy decoding", "Always picking the single most likely token (temperature 0). Repeatable, but can loop."],
    ["Sampling", "Drawing the next token at random according to its probability, like a weighted lottery."],
    ["Top-k", "Only the k most likely tokens can be drawn."],
    ["Top-p (nucleus sampling)", "Only the smallest group of top tokens whose probabilities add up to p can be drawn."],
    ["Min-p", "Only tokens with at least p × (top token's probability) can be drawn. Adapts to how sure the model is."],
    ["Seed", "The starting number for the random draws. The same seed repeats the same draws."],
    ["Repetition penalty", "Lowers the scores of tokens used recently, to stop loops."],
    ["Entropy", "How spread out the probabilities are, in bits. 2^entropy is the 'effective number of choices'."],
  ];
  $("gloss").innerHTML = GLOSSARY.map(([t, d]) => `<details><summary>${t}</summary><p class="small">${d}</p></details>`).join("");

  /* ------------------------------------------------------------------ */
  renderHero();
  wGenerate();
})();
