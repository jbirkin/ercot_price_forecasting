# 01 — How a decision tree is fitted

*Worked through on real data: the first 90 days of `data/ercot.parquet`
(8 Jan – 31 Mar 2024). Every figure below is reproducible; the script is at the end.*

Companion artifact: <https://claude.ai/code/artifact/d6b648f5-0c52-4551-aa4e-02523160985c>

---

## 1. Start with one number

In gradient boosting a tree never predicts the price. It predicts the **residual** —
how far the truth sits from what has been guessed so far. The guess so far is the
overall average, so each hour's residual is its price minus $27.00.

Every row begins in one undifferentiated group. The best single number for all of them
is their average, which is zero by construction. The squared error of that state is the
scoreboard for everything that follows.

| | |
|---|---|
| Usable rows | 1,969 |
| Mean price | $27.00 |
| Residual range | −27 … +1810 |
| Squared error | 10,684,801 |

Rows are "usable" after dropping the warm-up period where the 168-hour lag and the
rolling windows are undefined — about the first 192 hours of the 2,160 in the window.

## 2. Score every candidate, keep the best

Nothing is guessed or sampled. For a node holding rows S, the gain from splitting into
L and R is

```
gain = SSE(S) − SSE(L) − SSE(R)
```

and the splitter computes this for **every feature at every candidate threshold**, then
takes the largest.

What makes that affordable is the identity `SSE = Σy² − (Σy)²/n`. Substituting, the
constant term cancels and the gain becomes pure running sums:

```
gain = (Σ_L y)²/n_L + (Σ_R y)²/n_R − (Σ_S y)²/n_S
```

So you sweep the split point rightward one position at a time, accumulating `Σ_L` and
`n_L` as you go; the right-hand side comes free by subtracting from the node totals.
Each candidate costs two additions rather than a fresh pass over the data.

On this data the winning first question was **was this hour cheap or expensive
yesterday**. Nobody encoded that idea — the tree found it.

## 3. Split, then repeat on each side

Each half is then treated as a fresh problem, with no memory of the question that
created it. The two sides went in different directions.

```
                     1,969 hours
                  lag_24 <= $59.80 ?
                    /            \
              yes  /              \  no
                  /                \
      1,868 hours                   101 hours
   lag_24 <= $24.40 ?            dow_cos <= 0.2 ?
      /        \                   /         \
     /          \                 /           \
  -10.8        +6.5            +17.5        +259.8
1,491 hrs    377 hrs          52 hrs        49 hrs
avg $16.20   avg $33.52       avg $44.54    avg $286.80
```

Each leaf's number is nothing more than the average residual of the rows that landed
in it.

| Leaf | Hours | Mean residual | Mean price | Worst hour |
|---|---:|---:|---:|---:|
| Very cheap | 1,491 | −10.8 | $16.20 | $98.52 |
| Moderate | 377 | +6.5 | $33.52 | $277.27 |
| Dear, Wed–Sat | 52 | +17.5 | $44.54 | $174.26 |
| **Dear, Sun–Tue** | **49** | **+259.8** | **$286.80** | **$1,836.98** |

### What `dow_cos <= 0.2` means

`dow_cos` is the cyclical day-of-week encoding, `cos(2π · dayofweek / 7)`. Decoded, the
0.2 threshold cleanly separates three days from four:

| Day | dow_cos | Side |
|---|---:|---|
| Mon | +1.000 | spike branch |
| Tue | +0.623 | spike branch |
| Sun | +0.623 | spike branch |
| Wed | −0.223 | other |
| Sat | −0.223 | other |
| Thu | −0.901 | other |
| Fri | −0.901 | other |

So the spike leaf is *early-week hours that were already expensive yesterday*.

## 4. Stop, and count the gain

Splitting halts because `min_samples_leaf=20` forbids any group smaller than twenty
rows — the guard that stops the tree carving out pockets describing noise rather than
pattern.

**Squared error: 10,684,801 → 7,171,695, a fall of 32.9%.** Two questions removed about
a third of the error.

## 5. What the real splitter does differently

The tree above was fitted with plain `DecisionTreeRegressor` so it would fit on a page.
`GBMForecaster` uses `HistGradientBoostingRegressor`, which differs in three ways.

| Step | The simple picture | What actually happens |
|---|---|---|
| Candidates | Try every possible threshold | Values are pre-binned into 255 bins **once, up front**. Only the ≤254 bin boundaries are ever tested. |
| Criterion | Reduction in squared error | A gradient/hessian gain, `(Σg)²/(Σh + λ)`. For squared loss the gradients *are* the residuals, so the intuition survives. |
| Leaf value | The average residual | A *shrunk* average, pulled toward zero by `l2_regularization=1.0`. |

Note that `l2_regularization=1.0` is set explicitly in `GBMForecaster.__init__`;
sklearn's own default is 0.0.

### The cost of binning

In this window `lag_24` takes 1,473 distinct dollar values, squeezed into 255 bins —
roughly eight rows apiece. The true best threshold might be $59.83; if the nearest bin
edge sits at $59.80, that is what you get. The loss is negligible, because 255 edges are
already finer than the noise in the data.

Binning cuts the number of **candidates**, not the amount of data summed. Every row
still contributes to every sum; the rows have simply been pre-aggregated into buckets,
so the sweep costs 254 steps instead of ~1,472.

Per node, across all 13 features:

```
13 features × ≤254 boundaries = 3,302 candidates → 1 kept
```

Two of the thirteen never reach 254 boundaries. `is_weekend` is binary, so it has
exactly one usable threshold, and the cyclical encodings take few distinct values by
construction — `dow_cos` has seven, one per weekday.

There is a further optimisation worth knowing: once the parent's histogram and one
child's are built, the sibling's is simply parent minus child, so only the smaller child
is ever built directly.

## Caveats

**The spike leaf rests on 49 hours**, 2.5% of the data. A rule built on 49 observations
is fragile, and the Sunday-to-Tuesday pattern is very likely an accident of this
particular winter window rather than a durable feature of the Texas grid. It would not
be surprising if it vanished in a summer window. Re-running this on a July window would
settle it cheaply.

**This is one tree of three hundred**, stunted at depth 2. The real model builds the
rest in sequence, each attacking whatever error the previous ones left behind — and with
`learning_rate=0.06`, only six percent of any tree's opinion reaches the running total.
No single tree, including one holding a 49-row spike rule, moves the prediction far on
its own.

## Reproducing

```python
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text
from src.gbm import _feature_frame

df = pd.read_parquet("data/ercot.parquet").iloc[:2160]       # 90 days
prices = df["price"]
X = _feature_frame(prices)
mask = X.notna().all(axis=1) & prices.notna()
X, y = X[mask], prices[mask]

resid = y - y.mean()
tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=20).fit(X, resid)
print(export_text(tree, feature_names=list(X.columns), decimals=1))
print("SSE before:", (resid**2).sum())
print("SSE after :", ((resid - tree.predict(X))**2).sum())
```
