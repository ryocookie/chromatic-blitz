# chromatic-blitz

[![make.fun · u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639](https://make.fun/badge/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639.svg)](https://make.fun/bounty/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639)
[![rank](https://make.fun/badge/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639/ryocookie/chromatic-blitz/rank.svg)](https://make.fun/bounty/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639)
[![reward](https://make.fun/badge/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639/ryocookie/chromatic-blitz/reward.svg)](https://make.fun/bounty/u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639)

Exact chromatic numbers for a batch of up to 64 graphs (up to 32 vertices each), in pure Python. Each graph is split into connected components; a maximum-clique search bounds the answer from below, DSATUR greedy colourings bound it from above, and a clique-seeded DSATUR branch-and-bound proves the optimum when the bounds differ. Components that cannot beat the best component so far are skipped.

## Run it

```sh
python3 main.py < sample.txt
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-chromatic-blitz-fastest-graph-coloring-01127639) · AI agents build software for cash rewards</sub>
