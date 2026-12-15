/**
 * Temperature & Sampling Simulator: tiny Ollama client.
 *
 * Lets the page try sampling settings on a real model running on your own
 * computer with Ollama:
 *  - generate(): one sample with temperature / top_k / top_p / min_p / seed
 *  - nextTokenProbs(): the model's real top-N next-token probabilities,
 *    via Ollama's `logprobs` + `top_logprobs` (needs a recent Ollama)
 *
 * `fetch` is injected so tests can use a fake Ollama.
 * Browser: global `TSOllama`.  Node: require("./js/ollama.js").
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.TSOllama = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const DEFAULT_URL = "http://localhost:11434";

  function normalizeUrl(url) {
    let u = String(url || "").trim() || DEFAULT_URL;
    if (!/^https?:\/\//i.test(u)) u = "http://" + u;
    return u.replace(/\/+$/, "");
  }

  /** Shell commands that let a website's origin call Ollama, per OS. */
  function originCommands(origin) {
    const o = origin && origin !== "null" ? origin : "*";
    return {
      linux: `sudo systemctl edit ollama\n# add these two lines, then save:\n[Service]\nEnvironment="OLLAMA_ORIGINS=${o}"\n\nsudo systemctl restart ollama`,
      mac: `launchctl setenv OLLAMA_ORIGINS "${o}"\n# then quit Ollama from the menu bar and open it again`,
      windows: `# PowerShell (permanent):
setx OLLAMA_ORIGINS "${o}"
# then quit Ollama from the system tray and open it again

# Or just this once: quit Ollama from the tray first, then
$env:OLLAMA_ORIGINS="${o}"; ollama serve`,
      once: `# First quit the Ollama app if it is running, then:

# Linux / macOS (Terminal)
OLLAMA_ORIGINS="${o}" ollama serve

# Windows (PowerShell)
$env:OLLAMA_ORIGINS="${o}"; ollama serve`,
    };
  }

  /** Sampling settings in Ollama's option names. Zero/neutral values are sent as "off". */
  function toOptions({ temperature = 0.8, topK = 0, topP = 1, minP = 0, seed, numPredict = 40, repeatPenalty = 1 } = {}) {
    const o = { temperature, top_k: topK > 0 ? topK : 0, top_p: topP, min_p: minP, num_predict: numPredict, repeat_penalty: repeatPenalty };
    if (Number.isInteger(seed)) o.seed = seed;
    return o;
  }

  /** Turn Ollama's top_logprobs list into sorted [{token, prob}] (probabilities, not logs). */
  function topProbs(entry) {
    const list = (entry && entry.top_logprobs) || [];
    return list.map((t) => ({ token: t.token, logprob: t.logprob, prob: Math.exp(t.logprob) }))
      .sort((a, b) => b.logprob - a.logprob);
  }

  function createClient({ baseUrl = DEFAULT_URL, fetch: fetchFn, timeoutMs = 300000 } = {}) {
    const f = fetchFn || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
    if (!f) throw new Error("No fetch available");
    const base = normalizeUrl(baseUrl);

    async function call(path, body) {
      const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
      const timer = ctrl ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
      try {
        const res = await f(base + path, body === undefined ? { signal: ctrl && ctrl.signal } : {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body), signal: ctrl && ctrl.signal,
        });
        if (!res.ok) {
          let msg = `HTTP ${res.status}`;
          try { const j = await res.json(); if (j && j.error) msg += `: ${j.error}`; } catch (e) { /* not JSON */ }
          const err = new Error(msg);
          err.status = res.status;
          throw err;
        }
        return await res.json();
      } finally {
        if (timer) clearTimeout(timer);
      }
    }

    return {
      baseUrl: base,
      async version() { return (await call("/api/version")).version || "unknown"; },

      async listModels() {
        const r = await call("/api/tags");
        return (r.models || []).slice().sort((a, b) => (a.size || 0) - (b.size || 0))
          .map((m) => ({ name: m.name || m.model, size: m.size || 0 }));
      },

      /**
       * One sample. `raw` = continue the text as-is (best for "The cat sat on the");
       * raw false = use the model's chat format (best for questions).
       */
      async generate(model, prompt, settings = {}, { raw = true } = {}) {
        const r = await call("/api/generate", { model, prompt, raw, stream: false, options: toOptions(settings) });
        return { text: r.response || "", tokens: r.eval_count || 0, ms: (r.eval_duration || 0) / 1e6 };
      },

      /**
       * The model's real probabilities for the next token (top N).
       * Asks for 1 token with temperature 1, so the reported probabilities are
       * the model's own. Throws an error with code "NO_LOGPROBS" on Ollama
       * versions that don't support log probabilities yet.
       */
      async nextTokenProbs(model, prompt, topN = 20, { raw = true } = {}) {
        const r = await call("/api/generate", {
          model, prompt, raw, stream: false, logprobs: true, top_logprobs: topN,
          options: { num_predict: 1, temperature: 1, top_k: 0, top_p: 1, min_p: 0 },
        });
        const first = Array.isArray(r.logprobs) ? r.logprobs[0] : null;
        const list = topProbs(first);
        if (!list.length) {
          const err = new Error("This Ollama version doesn't return log probabilities. Update Ollama to use this.");
          err.code = "NO_LOGPROBS";
          throw err;
        }
        return list;
      },
    };
  }

  return Object.freeze({ DEFAULT_URL, normalizeUrl, originCommands, toOptions, topProbs, createClient });
});
