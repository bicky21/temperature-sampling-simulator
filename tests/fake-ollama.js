/**
 * A fake Ollama for tests (no dependencies). It answers like the real one:
 *  - /api/version, /api/tags, /api/generate (stream:false)
 *  - generation really samples, using this project's tiny language model,
 *    so temperature, top_k, top_p, min_p and seed behave like they do in Ollama
 *  - logprobs + top_logprobs (optional, to test old Ollama versions too)
 *  - CORS like Ollama: localhost origins allowed, others need allowedOrigins
 */
const http = require("http");
const C = require("../js/core.js");
const D = require("../js/data.js");

const MODEL = "fake-llama:1b";
const LM = C.trainLM(D.STORY);

function handleGenerate(body, { logprobs = true } = {}) {
  const o = body.options || {};
  const steps = C.generate(LM, body.prompt, {
    length: Math.max(1, o.num_predict || 40),
    temperature: o.temperature ?? 0.8, topK: o.top_k || 0, topP: o.top_p ?? 1, minP: o.min_p || 0,
    repeatPenalty: o.repeat_penalty || 1, order: "temp-last", seed: Number.isInteger(o.seed) ? o.seed : Math.floor(Math.random() * 1e9),
  });
  const words = steps.map((s) => s.word);
  const res = {
    done: true,
    response: words.map((w) => (/^[.,!?]$/.test(w) ? w : " " + w)).join(""),
    eval_count: words.length, eval_duration: words.length * 2e7,
  };
  if (logprobs && body.logprobs) {
    const probs = C.softmax(C.nextLogits(LM, C.tokenize(body.prompt)), 1);
    const ranked = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, body.top_logprobs || 0);
    res.logprobs = [{
      token: " " + words[0], logprob: Math.log(probs[LM.vocab.indexOf(words[0])]),
      top_logprobs: ranked.map(([p, i]) => ({ token: " " + LM.vocab[i], logprob: Math.log(p) })),
    }];
  }
  return res;
}

function route(path, body, opts) {
  if (path === "/api/version") return [200, { version: "0.0.0-fake" }];
  if (path === "/api/tags") return [200, { models: [{ name: MODEL, size: 1.3e9 }] }];
  if (path === "/api/generate") return body.model === MODEL ? [200, handleGenerate(body, opts)] : [404, { error: `model '${body.model}' not found` }];
  return [404, { error: "not found" }];
}

/** fetch() replacement for unit tests. */
function fakeFetch(opts = {}) {
  return async (url, o = {}) => {
    const [status, obj] = route(new URL(url).pathname, o.body ? JSON.parse(o.body) : {}, opts);
    return { ok: status < 400, status, json: async () => obj };
  };
}

/** Real HTTP server for browser tests. */
function startServer({ port = 11434, allowedOrigins = [], logprobs = true } = {}) {
  const ok = (o) => !o || /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(o) || allowedOrigins.includes(o);
  const server = http.createServer((req, res) => {
    const origin = req.headers.origin;
    if (origin && !ok(origin)) { res.writeHead(403); res.end(); return; }
    if (origin) {
      res.setHeader("Access-Control-Allow-Origin", origin);
      res.setHeader("Access-Control-Allow-Headers", "Content-Type");
      res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    }
    if (req.method === "OPTIONS") { res.writeHead(204); res.end(); return; }
    let data = "";
    req.on("data", (c) => (data += c));
    req.on("end", () => {
      const [status, obj] = route(req.url, data ? JSON.parse(data) : {}, { logprobs });
      res.writeHead(status, { "Content-Type": "application/json" });
      res.end(JSON.stringify(obj));
    });
  });
  return new Promise((resolve) => server.listen(port, "127.0.0.1", () => resolve(server)));
}

module.exports = { MODEL, fakeFetch, startServer };

if (require.main === module) {
  startServer({ port: +(process.argv[2] || 11434) }).then(() => console.log("fake Ollama running"));
}
