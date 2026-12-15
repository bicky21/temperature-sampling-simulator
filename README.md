# Temperature & Sampling Simulator

**See what temperature, top-k, top-p, min-p and seeds really do when an AI picks its next word.**

A language model doesn't choose one next word. It scores every possible word, turns the scores into probabilities, and **draws** one at random. This simulator lets you drag the temperature, cut the tail, write with a tiny language model in your browser, and try the same settings on a real model with Ollama.

### ▶ [Open the live simulator](https://bicky21.github.io/temperature-sampling-simulator/)

[![CI](https://github.com/bicky21/temperature-sampling-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/bicky21/temperature-sampling-simulator/actions/workflows/ci.yml)
[![Deploy](https://github.com/bicky21/temperature-sampling-simulator/actions/workflows/pages.yml/badge.svg)](https://bicky21.github.io/temperature-sampling-simulator/)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![No dependencies](https://img.shields.io/badge/dependencies-none-brightgreen.svg)

[![Temperature and sampling simulator](docs/screenshots/hero.png)](https://bicky21.github.io/temperature-sampling-simulator/)

---

## Contents

- [Screenshots](#screenshots)
- [What you can do](#what-you-can-do)
- [Try it with your own model (Ollama)](#try-it-with-your-own-model-ollama)
- [Tested with a real model](#tested-with-a-real-model)
- [Run it locally](#run-it-locally)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Further reading](#further-reading)

## Screenshots

### Temperature reshapes the odds
Drag the temperature and watch the next-word probabilities sharpen or flatten. The dashed line shows the model's own odds (temperature 1). **Draw 100 times**, and the thin black lines show how often each word actually came up.

![Temperature](docs/screenshots/hero.png)

### Cutting the tail: top-k, top-p and min-p
See exactly which words each setting removes, and how the remaining words share the probability. Switch the **order** to see why it matters: at temperature 2 with top-p 0.9, Ollama's order (cut first, temperature last) leaves 6 of 14 words, while Hugging Face's order (temperature first) leaves 9.

![Top-k, top-p, min-p](docs/screenshots/cut.png)

### Write with a tiny language model
A small trigram model trained in your browser on a short story. **Compare 3 temperatures** shows the classic problems: at 0 it loops ("The cat sat on the grass. In the garden. The cat sat on the grass…"), at 0.8 it makes sense, and at 1.6 it falls apart. Every word is shaded by how likely it was; hover to see the alternatives. Same seed = same text.

![Writer](docs/screenshots/writer.png)

### The trade-off: variety vs sense
Six texts at each temperature: variety (unique word pairs) rises, while sense (how likely the model finds its own words) falls after about 1.

![Trade-off](docs/screenshots/tradeoff.png)

### Works on phones, in light and dark mode

<img src="docs/screenshots/mobile-dark.png" alt="Mobile, dark mode" width="320">

## What you can do

| Feature | What it teaches |
|---|---|
| **Temperature slider** with live probabilities and random draws | How temperature changes the odds, and that sampling really is a weighted lottery |
| **The math, step by step** | Softmax: logit ÷ T → e^x → divide by the total |
| **Top-k, top-p and min-p**, with an order switch | How each one cuts unlikely words, why min-p adapts to the model's confidence, and why Ollama (temperature last) and Hugging Face (temperature first) give different results |
| **Tiny language model writer** with temperature, top-p, repetition penalty and seed | Loops vs nonsense, repeatable outputs with a seed |
| **Variety vs sense chart** | The quality-diversity trade-off |
| **Settings guide** | Starting points for code, chat and creative writing |
| **Connect your local Ollama** | A real model's next-word probabilities, seeded samples, a temperature comparison |
| **Quiz + glossary** | Check your understanding |

New to the topic? Read **[docs/CONCEPTS.md](docs/CONCEPTS.md)**, a beginner's guide in plain language.

## Try it with your own model (Ollama)

If you run models locally with [Ollama](https://ollama.com), the simulator can use a **real** model:

1. **Real next-word probabilities.** It asks Ollama for the model's top 20 next tokens with their probabilities (`logprobs` + `top_logprobs`), then reshapes them live with your temperature, top-k, top-p and min-p in **Ollama's own order** (cut first, temperature last), without sending a new request.
2. **Generate 3 samples** with seeds *s*, *s+1* and *s+2*.
3. **Compare temperatures 0, 0.8 and 1.6** with the same seed.

You can switch between continuing your text as-is (`raw` mode, good for "Once upon a time…") and the model's chat format (good for questions).

**Setup**
```bash
ollama pull llama3.2:1b
```

*Option A: run the simulator locally (no extra setup).* Ollama already accepts requests from `localhost`:
```bash
git clone https://github.com/bicky21/temperature-sampling-simulator.git
cd temperature-sampling-simulator
python3 -m http.server 8000      # open http://localhost:8000/#ollama
```

*Option B: use the live site.* First tell Ollama to accept requests from this one site, then restart Ollama:

| OS | Command |
|---|---|
| Linux | `sudo systemctl edit ollama`, add `[Service]` and `Environment="OLLAMA_ORIGINS=https://bicky21.github.io"`, then `sudo systemctl restart ollama` |
| macOS | `launchctl setenv OLLAMA_ORIGINS "https://bicky21.github.io"`, then quit and reopen Ollama |
| Windows | `setx OLLAMA_ORIGINS "https://bicky21.github.io"`, then quit and reopen Ollama from the tray |
| Just once (Linux / macOS) | `OLLAMA_ORIGINS="https://bicky21.github.io" ollama serve` |
| Just once (Windows PowerShell) | `$env:OLLAMA_ORIGINS="https://bicky21.github.io"; ollama serve` |

For "just once", quit the Ollama app first (tray or menu bar), or the command fails with "address already in use".

Then open the [live simulator's Ollama section](https://bicky21.github.io/temperature-sampling-simulator/#ollama). If your browser asks to allow access to devices on your local network, click **Allow**.

> **Security tip:** allow only this site's address, not `OLLAMA_ORIGINS="*"`. With `*`, *any* website you visit could use your Ollama.

**Notes**
- Next-word probabilities need a recent Ollama version with log-probability support; generating works on any version.
- The probabilities are re-scaled over the top 20 tokens, and the page shows what share of the model's total probability those 20 hold.

## Tested with a real model

The Ollama section was tested end to end on an everyday laptop:

| | |
|---|---|
| Ollama | 0.40.22 on Windows (PowerShell) |
| Model | `llama3.2` (Llama 3.2 3B Instruct, Q4_K_M, 1.87 GiB) |
| Hardware | Intel Core i5-1235U, CPU only, 16 GB RAM |
| Result | Connect, real next-word probabilities (`logprobs`) and seeded samples all worked |
| Speed | about 10.7 tokens per second while generating (CPU) |

Ollama's own log confirmed two things the simulator teaches:

- **Its default settings:** `top_k = 40, top_p = 0.900, min_p = 0.000, temp = 0.800`
- **Its sampler order:** `logits -> ?penalties -> ?dry -> ?top-n-sigma -> top-k -> ?typical -> top-p -> ?min-p -> ?xtc -> temp-ext -> dist`. That's the cuts first and temperature last, so the simulator now has an order switch, and the Ollama view uses Ollama's order.

## Run it locally

No install, no build step, no dependencies: plain HTML, CSS and JavaScript.

```bash
git clone https://github.com/bicky21/temperature-sampling-simulator.git
cd temperature-sampling-simulator
# Option 1: just open index.html in your browser (double-click works)
# Option 2: serve it
python3 -m http.server 8000   # then open http://localhost:8000
```

## Project structure

```
temperature-sampling-simulator/
├── index.html              # page layout
├── css/style.css           # styles (light + dark mode)
├── js/
│   ├── core.js             # pure logic: softmax, samplers, seeded RNG, tiny LM, metrics (tested)
│   ├── data.js             # example next-word scores + training story
│   ├── ollama.js           # tiny Ollama client: samples, logprobs
│   └── app.js              # UI
├── tests/
│   ├── core.test.js        # samplers, RNG, language model, metrics
│   ├── ollama.test.js      # Ollama client vs. a fake Ollama
│   └── fake-ollama.js      # fake Ollama that really samples (uses core.js)
├── docs/
│   ├── CONCEPTS.md         # beginner's guide
│   └── screenshots/
└── .github/workflows/      # CI tests + GitHub Pages deploy
```

**Design choices**
- **Logic separate from UI.** `core.js` is pure functions, so the maths is easy to test.
- **Repeatable randomness.** A seeded generator (mulberry32) powers every draw, like `seed` in real model APIs.
- **Greedy is really greedy.** At temperature 0 the first top word always wins, so the seed has no effect, just like real models.
- **Honest about what's simplified.** The next-word scores are made up for teaching. The writer is a trigram model, not a neural network: it shows how sampling works, not how smart models are. Libraries apply samplers in different orders, so the simulator lets you switch between Ollama / llama.cpp (cuts first, temperature last) and Hugging Face transformers (temperature first).
- **No stale files after an update.** The deploy stamps CSS and JS links with the commit id.

## Tests

```bash
npm test     # 28 tests, no install needed (Node 18+)
```

The tests check, among other things:
- softmax always adds up to 1; lower temperature sharpens and higher flattens; temperature 0 is greedy
- top-k, top-p and min-p keep exactly the right words, in both sampler orders (temperature first and Ollama's temperature last)
- the seeded generator repeats exactly, and 20,000 draws match the probabilities
- the same seed gives the same text, and temperature 0 ignores the seed
- a repetition penalty breaks greedy loops
- more temperature means more variety but less sense
- the Ollama client sends the right options, reads log probabilities, and handles older Ollama versions

## Contributing

Ideas: more samplers (typical-p, top-n-sigma, XTC, mirostat), beam search, editable next-word scores. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Further reading

- Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (2019): introduced top-p (nucleus) sampling
- Nguyen et al., [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082) (ICLR 2025)
- [Ollama API: generate](https://docs.ollama.com/api/generate) (options, `logprobs`, `top_logprobs`)

Also by me: [KV Cache Simulator](https://bicky21.github.io/_kv-cache-simulator__1995/) · [Tokenizer Bias Simulator](https://bicky21.github.io/tokenizer-bias-simulator/)

## License

[MIT](LICENSE) © 2026 Bicky Prasad Yadav
