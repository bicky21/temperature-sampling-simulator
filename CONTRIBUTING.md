# Contributing

Thanks for helping make sampling easier to understand!

## Setup

No build step and no dependencies. Open `index.html` directly, or run `npm start` and visit http://localhost:8000.

```bash
npm test     # runs all tests with Node's built-in test runner (Node 18+)
```

## Where things live

- **Logic** → `js/core.js`: softmax, temperature, top-k / top-p / min-p, seeded RNG, the tiny language model and metrics. Pure functions, no DOM.
- **Data** → `js/data.js`: the example next-word scores and the training story.
- **Ollama client** → `js/ollama.js`, tested against `tests/fake-ollama.js`.
- **UI** → `js/app.js`, `css/style.css`, `index.html`.

## Ideas

- More samplers: typical-p, top-n-sigma, XTC, mirostat
- A "sampler order" switch (temperature first vs. last) to show why order matters
- Beam search next to sampling
- Let users edit the next-word scores

## Before you open a pull request

1. Add or update tests for any change in `core.js` or `ollama.js`, and run `npm test`.
2. Check the page in light and dark mode, and at phone width (~390 px).
3. Keep the language beginner-friendly: short sentences, explain every term once.
