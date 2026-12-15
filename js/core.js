/**
 * Temperature & Sampling Simulator: core logic.
 *
 * Pure functions only (no DOM), tested with `npm test`.
 *  - softmax with temperature, and the truncation samplers top-k, top-p
 *    (nucleus) and min-p
 *  - a seeded random number generator, so results can be repeated
 *  - a tiny word-level language model (trigram with backoff) trained in
 *    the browser, plus text generation with all the sampling settings
 *  - metrics: entropy, variety (distinct-2), repetition, average probability
 *
 * Browser: global `TSCore`.  Node: require("./js/core.js").
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.TSCore = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /* ---------------------------------------------------------------- */
  /* Probabilities                                                     */
  /* ---------------------------------------------------------------- */

  /**
   * softmax(logits / T). Temperature 0 means "greedy": all probability on
   * the highest logit (the first one, if several tie), so the result never
   * depends on the random seed.
   */
  function softmax(logits, temperature = 1) {
    if (!logits.length) return [];
    const max = Math.max(...logits);
    if (!(temperature > 0)) {
      const best = logits.indexOf(max);
      return logits.map((_, i) => (i === best ? 1 : 0));
    }
    const exps = logits.map((l) => Math.exp((l - max) / temperature));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  }

  /** The softmax steps, for showing the math: logit, logit/T, exp, probability. */
  function softmaxSteps(logits, temperature) {
    const t = temperature > 0 ? temperature : 1e-9;
    const scaled = logits.map((l) => l / t);
    const max = Math.max(...scaled);
    const exps = scaled.map((s) => Math.exp(s - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return logits.map((l, i) => ({ logit: l, scaled: scaled[i], exp: exps[i], prob: exps[i] / sum }));
  }

  const normalize = (p) => {
    const s = p.reduce((a, b) => a + b, 0);
    return s > 0 ? p.map((x) => x / s) : p.slice();
  };

  /** Indexes from most to least likely (stable for ties). */
  const order = (probs) => probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).map((x) => x[1]);

  /** Keep only the k most likely tokens (k <= 0 means off). */
  function topK(probs, k) {
    if (!(k > 0) || k >= probs.length) return probs.map(() => true);
    const keep = new Set(order(probs).slice(0, k));
    return probs.map((_, i) => keep.has(i));
  }

  /** Keep the smallest set of top tokens whose probabilities add up to at least p (p >= 1 means off). */
  function topP(probs, p) {
    if (!(p < 1)) return probs.map(() => true);
    const keep = new Set();
    let sum = 0;
    for (const i of order(probs)) {
      keep.add(i);
      sum += probs[i];
      if (sum >= p) break;
    }
    return probs.map((_, i) => keep.has(i));
  }

  /** Keep tokens with probability >= minP × (probability of the top token) (0 means off). */
  function minP(probs, m) {
    if (!(m > 0)) return probs.map(() => true);
    const cut = Math.max(...probs) * m;
    return probs.map((x) => x >= cut);
  }

  /**
   * The full sampler chain. Libraries apply the steps in different orders:
   *  - "temp-first" (Hugging Face transformers): temperature, then top-k,
   *    top-p and min-p decide what to cut from the reshaped odds.
   *  - "temp-last" (Ollama / llama.cpp): top-k, top-p and min-p cut using
   *    the model's own odds, then temperature reshapes what is left.
   *    Ollama's log shows it: top-k -> top-p -> min-p -> temp -> dist.
   * @returns {{base:number[], kept:boolean[], probs:number[], keptCount:number}}
   *   base  = after temperature only (nothing cut), probs = final (cut tokens are 0)
   */
  function samplerChain(logits, { temperature = 1, topK: k = 0, topP: p = 1, minP: m = 0, order: ord = "temp-first" } = {}) {
    const base = softmax(logits, temperature);
    const ref = ord === "temp-last" ? softmax(logits, 1) : base; // odds the cuts look at
    let kept = ref.map(() => true);
    const apply = (mask) => { kept = kept.map((v, i) => v && mask[i]); };
    const current = () => normalize(ref.map((x, i) => (kept[i] ? x : 0)));
    apply(topK(ref, k));
    apply(topP(current(), p));
    apply(minP(current(), m));
    const probs = ord === "temp-last"
      ? softmax(logits.map((l, i) => (kept[i] ? l : -Infinity)), temperature)
      : current();
    return { base, kept, probs, keptCount: kept.filter(Boolean).length };
  }

  /** Entropy in bits: 0 = certain; higher = more spread out. */
  function entropy(probs) {
    return -probs.reduce((a, p) => a + (p > 0 ? p * Math.log2(p) : 0), 0);
  }

  /** "Effective number of choices" = 2^entropy. */
  const effectiveChoices = (probs) => 2 ** entropy(probs);

  /* ---------------------------------------------------------------- */
  /* Seeded randomness                                                 */
  /* ---------------------------------------------------------------- */

  /** mulberry32: small, fast, seeded random numbers in [0, 1). Same seed, same numbers. */
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** Pick an index with the given probabilities. */
  function sample(probs, random) {
    const r = random();
    let acc = 0, last = -1;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] <= 0) continue;
      acc += probs[i];
      last = i;
      if (r < acc) return i;
    }
    return last; // floating-point safety
  }

  /* ---------------------------------------------------------------- */
  /* Tiny language model                                               */
  /* ---------------------------------------------------------------- */

  /** Words and punctuation, lower-cased. */
  function tokenize(text) {
    return (String(text).toLowerCase().match(/[a-z']+|[.,!?]/g) || []);
  }

  const bump = (map, key, word) => {
    let m = map.get(key);
    if (!m) map.set(key, (m = new Map()));
    m.set(word, (m.get(word) || 0) + 1);
  };

  /**
   * Train a trigram model with backoff to bigrams and single words.
   * P(w | a b) = 0.7·P3 + 0.25·P2 + 0.05·P1 (missing parts are skipped and
   * the rest re-weighted). Logits are log-probabilities over the vocabulary.
   */
  function trainLM(text) {
    const toks = tokenize(text);
    const vocab = [...new Set(toks)].sort();
    const uni = new Map(), bi = new Map(), tri = new Map();
    for (let i = 0; i < toks.length; i++) {
      uni.set(toks[i], (uni.get(toks[i]) || 0) + 1);
      if (i >= 1) bump(bi, toks[i - 1], toks[i]);
      if (i >= 2) bump(tri, toks[i - 2] + " " + toks[i - 1], toks[i]);
    }
    const total = toks.length;
    return { vocab, uni, bi, tri, total, size: toks.length };
  }

  /** Next-word logits (log-probabilities) for the whole vocabulary, given the words so far. */
  function nextLogits(lm, context) {
    const a = context[context.length - 2], b = context[context.length - 1];
    const m3 = a && b ? lm.tri.get(a + " " + b) : null;
    const m2 = b ? lm.bi.get(b) : null;
    const sum = (m) => [...m.values()].reduce((x, y) => x + y, 0);
    const parts = [];
    if (m3) parts.push([0.7, m3, sum(m3)]);
    if (m2) parts.push([0.25, m2, sum(m2)]);
    parts.push([0.05, lm.uni, lm.total]);
    const wsum = parts.reduce((x, p) => x + p[0], 0);
    return lm.vocab.map((w) => {
      let p = 0;
      for (const [weight, m, n] of parts) p += (weight / wsum) * ((m.get(w) || 0) / n);
      return Math.log(p);
    });
  }

  /**
   * Penalize recently used words (like llama.cpp's repeat_penalty):
   * positive logits are divided, negative ones multiplied, by `penalty`.
   */
  function repetitionPenalty(logits, vocab, recent, penalty) {
    if (!(penalty > 1) || !recent.length) return logits;
    const seen = new Set(recent);
    return logits.map((l, i) => (seen.has(vocab[i]) ? (l > 0 ? l / penalty : l * penalty) : l));
  }

  /**
   * Generate `length` words after `prompt`.
   * Each step records the chosen word, its final probability, its rank,
   * and the top alternatives, so the UI can explain every choice.
   */
  function generate(lm, prompt, { length = 30, temperature = 1, topK: k = 0, topP: p = 1, minP: m = 0,
    repeatPenalty = 1, repeatLastN = 16, seed = 1, order: ord = "temp-first" } = {}) {
    const random = rng(seed);
    const words = tokenize(prompt);
    const steps = [];
    for (let s = 0; s < length; s++) {
      let logits = nextLogits(lm, words);
      logits = repetitionPenalty(logits, lm.vocab, words.slice(-repeatLastN), repeatPenalty);
      const chain = samplerChain(logits, { temperature, topK: k, topP: p, minP: m, order: ord });
      const i = sample(chain.probs, random);
      const ranked = order(chain.base);
      steps.push({
        word: lm.vocab[i],
        prob: chain.probs[i],
        rank: ranked.indexOf(i) + 1,
        choices: chain.keptCount,
        top: ranked.slice(0, 5).map((j) => [lm.vocab[j], chain.probs[j]]),
      });
      words.push(lm.vocab[i]);
    }
    return steps;
  }

  /** Join words back into readable text (no space before punctuation, capitals after full stops). */
  function detokenize(words) {
    let out = "", cap = true;
    for (const w of words) {
      const punct = /^[.,!?]$/.test(w);
      const word = cap && !punct ? w[0].toUpperCase() + w.slice(1) : w;
      out += (out && !punct ? " " : "") + word;
      if (!punct) cap = false;
      if (/[.!?]/.test(w)) cap = true;
    }
    return out;
  }

  /* ---------------------------------------------------------------- */
  /* Quality metrics                                                   */
  /* ---------------------------------------------------------------- */

  /** Share of word pairs that are unique (1 = no repeated pairs: lots of variety). */
  function distinct2(words) {
    if (words.length < 2) return 1;
    const pairs = [];
    for (let i = 1; i < words.length; i++) pairs.push(words[i - 1] + " " + words[i]);
    return new Set(pairs).size / pairs.length;
  }

  /** Average probability the model itself (at temperature 1) gave to each chosen word: higher = more sensible. */
  function avgModelProb(lm, prompt, words) {
    const ctx = tokenize(prompt);
    let sum = 0;
    for (const w of words) {
      const probs = softmax(nextLogits(lm, ctx), 1);
      sum += probs[lm.vocab.indexOf(w)] || 0;
      ctx.push(w);
    }
    return words.length ? sum / words.length : 0;
  }

  /**
   * Generate several samples at each temperature and measure variety vs sense.
   * @returns {{t:number, variety:number, sense:number}[]}
   */
  function temperatureSweep(lm, prompt, { temps = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2], samples = 6, length = 30, topP: p = 1 } = {}) {
    return temps.map((t) => {
      let variety = 0, sense = 0;
      for (let s = 1; s <= samples; s++) {
        const words = generate(lm, prompt, { length, temperature: t, topP: p, seed: s * 7919 }).map((x) => x.word);
        variety += distinct2(words);
        sense += avgModelProb(lm, prompt, words);
      }
      return { t, variety: variety / samples, sense: sense / samples };
    });
  }

  return Object.freeze({
    softmax, softmaxSteps, topK, topP, minP, samplerChain, entropy, effectiveChoices,
    rng, sample, tokenize, trainLM, nextLogits, repetitionPenalty, generate, detokenize,
    distinct2, avgModelProb, temperatureSweep,
  });
});
