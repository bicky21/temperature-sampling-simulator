// Tests for js/ollama.js against a fake Ollama. Run with:  npm test
const test = require("node:test");
const assert = require("node:assert/strict");
const O = require("../js/ollama.js");
const { MODEL, fakeFetch } = require("./fake-ollama.js");

test("originCommands include a PowerShell command for Windows", () => {
  const c = O.originCommands("https://bicky21.github.io");
  assert.match(c.windows, /\$env:OLLAMA_ORIGINS="https:\/\/bicky21\.github\.io"; ollama serve/);
  assert.match(c.once, /\$env:OLLAMA_ORIGINS=/);
  assert.match(c.once, /OLLAMA_ORIGINS="https:\/\/bicky21\.github\.io" ollama serve/);
});

test("normalizeUrl and originCommands", () => {
  assert.equal(O.normalizeUrl(" localhost:11434/ "), "http://localhost:11434");
  assert.match(O.originCommands("https://bicky21.github.io").mac, /launchctl setenv OLLAMA_ORIGINS "https:\/\/bicky21\.github\.io"/);
  assert.match(O.originCommands("null").once, /OLLAMA_ORIGINS="\*"/);
});

test("toOptions uses Ollama's names and only sends an integer seed", () => {
  const o = O.toOptions({ temperature: 0.5, topK: 40, topP: 0.9, minP: 0.05, seed: 7, numPredict: 30 });
  assert.deepEqual(o, { temperature: 0.5, top_k: 40, top_p: 0.9, min_p: 0.05, num_predict: 30, repeat_penalty: 1, seed: 7 });
  assert.equal("seed" in O.toOptions({ seed: undefined }), false);
  assert.equal(O.toOptions({ topK: 0 }).top_k, 0);
});

test("topProbs converts log probabilities and sorts them", () => {
  const list = O.topProbs({ top_logprobs: [{ token: "b", logprob: Math.log(0.2) }, { token: "a", logprob: Math.log(0.7) }] });
  assert.deepEqual(list.map((t) => t.token), ["a", "b"]);
  assert.ok(Math.abs(list[0].prob - 0.7) < 1e-12);
});

test("connects and lists models", async () => {
  const c = O.createClient({ fetch: fakeFetch() });
  assert.equal(await c.version(), "0.0.0-fake");
  assert.deepEqual((await c.listModels()).map((m) => m.name), [MODEL]);
});

test("same seed gives the same text; temperature 0 ignores the seed", async () => {
  const c = O.createClient({ fetch: fakeFetch() });
  const run = (s) => c.generate(MODEL, "The old woman", s).then((r) => r.text);
  assert.equal(await run({ temperature: 1, seed: 3 }), await run({ temperature: 1, seed: 3 }));
  assert.notEqual(await run({ temperature: 1, seed: 3 }), await run({ temperature: 1, seed: 4 }));
  assert.equal(await run({ temperature: 0, seed: 1 }), await run({ temperature: 0, seed: 2 }));
});

test("nextTokenProbs returns the top-N real probabilities", async () => {
  const c = O.createClient({ fetch: fakeFetch() });
  const list = await c.nextTokenProbs(MODEL, "The cat sat on the", 10);
  assert.equal(list.length, 10);
  assert.ok(list[0].prob >= list[1].prob);
  assert.ok(list.reduce((a, t) => a + t.prob, 0) <= 1 + 1e-9);
});

test("old Ollama without logprobs gives a clear error", async () => {
  const c = O.createClient({ fetch: fakeFetch({ logprobs: false }) });
  await assert.rejects(c.nextTokenProbs(MODEL, "The cat", 5), (e) => e.code === "NO_LOGPROBS");
});

test("errors are readable", async () => {
  const c = O.createClient({ fetch: fakeFetch() });
  await assert.rejects(c.generate("missing:7b", "hi"), /HTTP 404: model 'missing:7b' not found/);
});
