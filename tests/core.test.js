// Unit tests for js/core.js. Run with:  npm test
const test = require("node:test");
const assert = require("node:assert/strict");
const C = require("../js/core.js");
const D = require("../js/data.js");

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
const sum = (a) => a.reduce((x, y) => x + y, 0);
const LOGITS = D.NEXT_WORD.candidates.map((c) => c[1]);

test("softmax gives probabilities that add up to 1", () => {
  for (const t of [0.1, 0.5, 1, 2, 5]) close(sum(C.softmax(LOGITS, t)), 1);
  const p = C.softmax([2, 1, 0], 1);
  close(p[0] / p[1], Math.E); // one logit apart = e times more likely at T=1
});

test("low temperature sharpens, high temperature flattens", () => {
  const cold = C.softmax(LOGITS, 0.3), warm = C.softmax(LOGITS, 1), hot = C.softmax(LOGITS, 3);
  assert.ok(cold[0] > warm[0] && warm[0] > hot[0]);
  assert.ok(C.entropy(cold) < C.entropy(warm) && C.entropy(warm) < C.entropy(hot));
  // very high temperature approaches uniform
  close(C.softmax(LOGITS, 1e6)[0], 1 / LOGITS.length, 1e-4);
});

test("temperature 0 is greedy (first top word wins a tie)", () => {
  assert.deepEqual(C.softmax([1, 3, 2], 0), [0, 1, 0]);
  assert.deepEqual(C.softmax([3, 3, 1], 0), [1, 0, 0]);
});

test("softmaxSteps matches softmax", () => {
  const steps = C.softmaxSteps(LOGITS, 0.7);
  C.softmax(LOGITS, 0.7).forEach((p, i) => close(steps[i].prob, p));
  close(steps[0].scaled, LOGITS[0] / 0.7);
});

test("top-k keeps the k most likely", () => {
  assert.deepEqual(C.topK([0.1, 0.5, 0.3, 0.1], 2), [false, true, true, false]);
  assert.ok(C.topK([0.2, 0.8], 0).every(Boolean)); // off
});

test("top-p keeps the smallest set reaching p", () => {
  assert.deepEqual(C.topP([0.5, 0.3, 0.15, 0.05], 0.75), [true, true, false, false]);
  assert.deepEqual(C.topP([0.5, 0.3, 0.15, 0.05], 0.81), [true, true, true, false]);
  assert.ok(C.topP([0.5, 0.5], 1).every(Boolean)); // off
});

test("min-p keeps tokens with at least minP × top probability", () => {
  // top = 0.6, minP 0.1 -> cut below 0.06
  assert.deepEqual(C.minP([0.6, 0.3, 0.07, 0.03], 0.1), [true, true, true, false]);
});

test("samplerChain cuts and re-normalizes", () => {
  const r = C.samplerChain(LOGITS, { temperature: 1, topK: 5, topP: 1, minP: 0 });
  assert.equal(r.keptCount, 5);
  close(sum(r.probs), 1);
  assert.equal(r.probs.filter((p) => p > 0).length, 5);
  assert.ok(r.probs[0] > r.base[0]); // re-normalized share grows
  const off = C.samplerChain(LOGITS, { temperature: 1 });
  assert.equal(off.keptCount, LOGITS.length);
});

test("seeded RNG repeats exactly, different seeds differ", () => {
  const a = C.rng(42), b = C.rng(42), c = C.rng(7);
  const sa = Array.from({ length: 5 }, a), sb = Array.from({ length: 5 }, b), sc = Array.from({ length: 5 }, c);
  assert.deepEqual(sa, sb);
  assert.notDeepEqual(sa, sc);
  assert.ok(sa.every((x) => x >= 0 && x < 1));
});

test("sampling frequencies match the probabilities", () => {
  const probs = [0.6, 0.3, 0.1], r = C.rng(1), counts = [0, 0, 0];
  for (let i = 0; i < 20000; i++) counts[C.sample(probs, r)]++;
  probs.forEach((p, i) => close(counts[i] / 20000, p, 0.015));
  // never picks a cut (zero-probability) token
  for (let i = 0; i < 1000; i++) assert.notEqual(C.sample([0.5, 0, 0.5], r), 1);
});

test("tiny LM: trained on the story, predicts likely words", () => {
  const lm = C.trainLM(D.STORY);
  assert.ok(lm.vocab.length > 100);
  const probs = C.softmax(C.nextLogits(lm, C.tokenize("the cat sat on the")), 1);
  const top = lm.vocab[probs.indexOf(Math.max(...probs))];
  assert.ok(["mat", "grass", "sofa", "floor", "wall", "bed"].includes(top), top);
  close(sum(probs), 1, 1e-6);
});

test("generate: same seed gives the same text, different seeds differ", () => {
  const lm = C.trainLM(D.STORY);
  const g = (seed) => C.generate(lm, "The old woman", { length: 25, temperature: 1, seed }).map((s) => s.word).join(" ");
  assert.equal(g(5), g(5));
  assert.notEqual(g(5), g(6));
});

test("generate: temperature 0 ignores the seed (greedy)", () => {
  const lm = C.trainLM(D.STORY);
  const g = (seed) => C.generate(lm, "The cat sat on the", { length: 20, temperature: 0, seed }).map((s) => s.word).join(" ");
  assert.equal(g(1), g(999));
});

test("repetition penalty reduces loops at low temperature", () => {
  const lm = C.trainLM(D.STORY);
  const words = (rp) => C.generate(lm, "The cat sat on the", { length: 40, temperature: 0, repeatPenalty: rp }).map((s) => s.word);
  assert.ok(C.distinct2(words(1.3)) > C.distinct2(words(1)));
});

test("sweep: more temperature = more variety but less sense", () => {
  const lm = C.trainLM(D.STORY);
  const s = C.temperatureSweep(lm, "The cat sat on the", { temps: [0, 1, 2] });
  assert.ok(s[2].variety > s[0].variety, "variety rises");
  assert.ok(s[2].sense < s[1].sense, "sense falls at high temperature");
});

test("detokenize joins words and fixes capitals", () => {
  assert.equal(C.detokenize(["the", "cat", "sat", ".", "it", "ran", "!"]), "The cat sat. It ran!");
  assert.equal(C.distinct2(["a", "b", "a", "b"]), 2 / 3);
});

test("sampler order: same result when nothing is cut", () => {
  const a = C.samplerChain(LOGITS, { temperature: 1.7 });
  const b = C.samplerChain(LOGITS, { temperature: 1.7, order: "temp-last" });
  a.probs.forEach((p, i) => close(p, b.probs[i]));
});

test("sampler order: Ollama's temperature-last keeps fewer words when it's hot", () => {
  // top-p 0.9 at temperature 2: temperature-first flattens the odds before cutting (keeps more words);
  // temperature-last (Ollama / llama.cpp) cuts using the model's own odds (keeps fewer)
  const first = C.samplerChain(LOGITS, { temperature: 2, topP: 0.9 });
  const last = C.samplerChain(LOGITS, { temperature: 2, topP: 0.9, order: "temp-last" });
  assert.ok(last.keptCount < first.keptCount, `${last.keptCount} vs ${first.keptCount}`);
  close(sum(last.probs), 1);
  assert.equal(last.probs.filter((p) => p > 0).length, last.keptCount);
});

test("sampler order: temperature-last at 0 is still greedy", () => {
  const r = C.samplerChain(LOGITS, { temperature: 0, topK: 5, order: "temp-last" });
  assert.equal(r.probs[0], 1);
});
