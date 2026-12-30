# Bounded Merge-Width from Depth-One Density Bounds on Once-Subdivided Outputs of First-Order Transductions

**Qian Peng and Peiwei Wu**  
Version 1.0.1 · December 30, 2026 · [Repository](https://github.com/zxcipo753/dense-bounded-expansion-merge-width-conj117)

Qian Peng is the corresponding author. [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)

## Result

[The manuscript](main.tex) proves implication $(3) \Rightarrow (1)$ of [Conjecture 1.17 of Dreier and Toruńczyk](https://arxiv.org/abs/2502.18065v2). A class of finite simple graphs has bounded merge-width if every weakly sparse subclass of each of its first-order transduction images without copying has bounded expansion.

It suffices to bound, separately for each fixed transduction, the edge-to-vertex ratio of graphs $F$ whose once-subdivided versions occur as outputs. Each such output excludes $K_{2,2}$ and has $F$ as a depth-one minor. For each integer $r \ge 1$ the proof gives the uniform bound

$$
\operatorname{mw}_r(G) \le \max\{1, Lk, (4k(16k^2+2k)+1)^{15r}\}.
$$

Sections 2 through 4 specify $L$ and $k$ in terms of the class and $r$. Sections 5 and 6 show why the exponent is independent of the number of transitions. At each level before the final merge, every previously resolved pair is joined by a walk of length at most 15 in the current disagreement graph. A radius-$r$ ball in the union of all resolutions therefore lies in a current radius-$15r$ ball, counted against the old partition.

The proof is self-contained. Section 7 compares the construction with earlier work, explains why the subdivision condition is equivalent to linear neighborhood complexity in every image under the same convention, and gives examples showing where weaker local conditions fail.

## Changes in v1.0.1

- Added comparisons in Section 7 and at the relevant arguments on grouped deletion, refinement of types, sampling, rectangle distances and the use of transversals to control past resolutions. The references identify the versions available by December 30, 2026. The theorem, bounds and proofs are unchanged.
- Completed the definition locators in Dreier and Toruńczyk v2 for transductions and the dense analogue of bounded expansion.
- Fixed the auxiliary width-one test. In v1.0.0 it required every internal cell to be homogeneous in the original graph, accepting only 2 of the 64 four-vertex graphs. It now checks distinct parts and allows repairs within old parts. Added an edge-plus-isolate regression and a graph-by-graph comparison with `game` at all three radii. The exact search and its 52/12 counts are unchanged.
- Updated the software citation and Zenodo metadata to version 1.0.1.

## Reproduce the finite checks

Run this command from the directory containing [verify.py](verify.py) with Python 3.8 or later and assertions enabled. The script uses the standard library and fixes the seed for its sampled examples.

```sh
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
```

A successful run exits with status zero, writes nothing to standard error, and ends with `PASS all finite controls`.

| Check | Coverage |
| --- | --- |
| Merge sequences | 64 labeled four-vertex graphs at each of three radii. At each radius, 52 have width one and 12 have width two. |
| Auxiliary width-one test | Accepts the three-vertex graph with one edge and agrees with all 192 exact decisions at radii 1, 2 and 3. |
| Projections | All 256 families on three coordinates, 65,536 ordered pairs of families, and the polynomial deletion identity. |
| Rectangles | All 65,536 binary four-by-four matrices, including 98 exceptional checkerboards. |
| Resolutions | 7,424 level configurations and 15,084 checks of reversed defaults. |
| Construction | Map extraction, growing samples, batch expiry, potential gains, threshold failures, and the two formula budgets. |

These checks cover finite instances. The proof in the manuscript establishes the statements for arbitrary graph orders, formulas and radii.

## Citation and license

[CITATION.cff](CITATION.cff) gives the software citation and the preferred article citation. The [archive metadata](.zenodo.json) describes the preprint. This release is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

## Author contributions and AI disclosure

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
