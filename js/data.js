/**
 * Temperature & Sampling Simulator: data.
 *  - NEXT_WORD: example next-word scores (logits) for "The cat sat on the …"
 *    Made up for teaching, but shaped like a real model's output: a few
 *    likely words, then a long tail of unlikely ones.
 *  - STORY: a small original text the in-browser language model learns from.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.TSData = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const NEXT_WORD = Object.freeze({
    prompt: "The cat sat on the",
    candidates: Object.freeze([
      ["mat", 4.0], ["floor", 3.3], ["sofa", 3.0], ["bed", 2.6], ["chair", 2.3],
      ["roof", 1.7], ["table", 1.4], ["windowsill", 1.2], ["grass", 0.8], ["keyboard", 0.3],
      ["moon", -0.8], ["piano", -1.2], ["banana", -2.0], ["volcano", -2.6],
    ]),
  });

  const STORY = `
The little cat lived in a small house near the river. Every morning the little cat sat on the mat and watched the birds.
The birds sang in the tall tree near the house. The cat liked the birds, but the birds did not like the cat.
One day the little cat walked to the river. The river was cold and the water was fast.
The cat sat on the grass and looked at the water. A small fish jumped out of the water and the cat jumped back.
The cat ran back to the house and sat on the sofa. The old woman in the house gave the cat some milk.
The old woman lived alone with the cat. Every evening she sat on the chair near the window and read a book.
The cat sat on the floor next to her chair and slept. The house was quiet and warm.
One night the wind was strong and the rain was loud. The cat was afraid of the wind and hid under the bed.
The old woman found the cat under the bed and gave the cat a warm blanket.
In the morning the sun was bright and the sky was blue. The cat walked to the garden and sat on the wall.
A dog walked past the garden. The dog looked at the cat and the cat looked at the dog.
The dog was big and brown, and the cat was small and grey. The dog barked and the cat ran up the tree.
The birds in the tree were angry with the cat. The cat sat in the tree and waited for the dog to go away.
After a long time the dog walked back to the village. The cat came down from the tree and walked to the house.
The old woman was in the garden with her flowers. She smiled at the cat and the cat sat on the grass near her.
Every day the old woman worked in the garden and the cat watched the birds.
In the summer the garden was full of flowers, and the birds sang every morning.
In the winter the garden was cold, and the cat slept on the bed near the fire.
The old woman liked the cat, and the cat liked the old woman. They lived in the small house near the river for many years.
One morning a little girl came to the house with her mother. The little girl saw the cat on the mat and laughed.
The cat walked to the little girl and sat on her shoes. The little girl gave the cat a piece of bread.
The mother and the old woman drank tea in the garden. The little girl and the cat played on the grass.
In the evening the little girl went back to the village with her mother. The cat sat on the wall and watched them go.
The next day the little girl came back with a small ball. The cat ran after the ball and the little girl laughed again.
After that day the little girl came to the house every week, and the cat waited for her on the wall.
`;

  /** Prompts that work well with the tiny model (all words are in the story). */
  const PROMPTS = Object.freeze([
    "The cat sat on the", "The old woman", "One day the little", "In the morning the", "The dog looked at",
  ]);

  return Object.freeze({ NEXT_WORD, STORY, PROMPTS });
});
