# Temperature and Sampling: A Beginner's Guide

This guide explains everything the simulator shows, step by step, in plain language. No machine-learning background needed.

## 1. A model doesn't pick one word, it scores them all

When a language model writes, it produces text one token (roughly one word) at a time. For each step it gives **every** token in its vocabulary a score called a **logit**. Higher means "more likely to come next".

For "The cat sat on the …", the scores might be: mat 4.0, floor 3.3, sofa 3.0 … banana −2.0.

## 2. Softmax turns scores into probabilities

```
P(word) = e^(logit ÷ T) ÷ (sum of e^(logit ÷ T) over all words)
```

1. Divide every logit by the **temperature** T.
2. Raise *e* (≈ 2.718) to that power. Bigger scores grow much bigger.
3. Divide by the total, so all the probabilities add up to 100%.

At T = 1, two words that are 1 logit apart differ by a factor of *e* ≈ 2.7.

## 3. Temperature reshapes the odds

| Temperature | What happens | "mat" in the simulator |
|---|---|---|
| **0** | Always the top word (*greedy decoding*) | 100% |
| **0.2** | Very sharp: almost always the top word | 96% |
| **0.8** | Ollama's default (with top-k 40, top-p 0.9): mostly likely words, some variety | 46% |
| **1** | The model's own odds | 38% |
| **2** | Flat: unlikely words get a real chance | 21% |

Temperature doesn't add knowledge; it only changes how adventurous the draw is.

## 4. Then the model draws

The next word is chosen at random, weighted by the probabilities, like a lottery where "mat" has 46 tickets and "banana" has a fraction of one. That's **sampling**. Repeat it for every word, and small chances add up: over hundreds of words, an unlikely word eventually gets picked.

## 5. Cutting the tail

These settings remove unlikely words *before* the draw, then share their probability among the rest:

| Setting | Keeps | Good for |
|---|---|---|
| **Top-k** | The k most likely words | A simple hard limit |
| **Top-p** (nucleus) | The fewest top words that add up to p (e.g. 90%) | Adapts: few words when the model is sure, more when unsure |
| **Min-p** | Words with at least p × the top word's probability | Stays sensible even at high temperature |

Example: min-p 0.1 with the top word at 60% → words below 6% are cut.

### Order matters

Libraries don't all apply these steps in the same order:

| Library | Order | Effect at a high temperature |
|---|---|---|
| **Ollama / llama.cpp** | top-k → top-p → min-p → **temperature** | Cuts use the model's own odds, so silly words stay cut |
| **Hugging Face transformers** | **temperature** → top-k → top-p → min-p | Temperature flattens the odds first, so more words survive the cut |

Ollama prints its order in its log: `top-k -> typical -> top-p -> min-p -> xtc -> temp-ext -> dist`. Try both orders in the simulator's *Cutting the tail* section.

## 6. The seed makes it repeatable

The "random" draws come from a pseudo-random number generator that starts from a **seed**. Same seed + same settings + same model = exactly the same text. Fix the seed when you test or compare prompts, so the only thing changing is the thing you changed.

## 7. The trade-off

- **Too cold** (near 0): safe, but repetitive. Greedy decoding often gets stuck in loops: "The cat sat on the grass. In the garden. The cat sat on the grass…"
- **Too hot** (above ~1.3): varied, but words stop making sense.
- **In between**, plus a tail cut (top-p or min-p), usually gives the best text.

A **repetition penalty** lowers the scores of recently used words. It's another way to break loops.

## 8. Try it in the simulator

1. Drag the temperature at the top from 0 to 2 and watch "mat" lose its lead.
2. Click **Draw 100 times** and compare the black lines (what happened) with the bars (what should happen).
3. In *Cutting the tail*, try **Min-p 0.1**, then raise the temperature: the silly words stay cut. Then switch the **order** and watch more words survive.
4. In the writer, click **Compare 3 temperatures** to see the loop, the sweet spot and the nonsense.
5. Generate twice with the same seed: identical text. Click **New seed**: different text.
6. With Ollama, look at a real model's next-word probabilities and change the temperature.

## Further reading

- Holtzman et al. (2019), [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): introduced top-p (nucleus) sampling
- Nguyen et al. (2024), [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082), ICLR 2025
