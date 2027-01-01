# A Density Characterization of Bounded Merge-Width and a Cubic-Time Construction

**Qian Peng and Peiwei Wu**  
December 30, 2026 · [Zenodo collection](https://doi.org/10.5281/zenodo.25786679) · [Manuscript](main.tex) · [Repository](https://github.com/zxcipo753/dense-bounded-expansion-merge-width-conj117)

Correspondence goes to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).

## Result

Fix a first-order transduction without copying. Look at all graphs $F$ whose entire once-subdivisions occur as outputs, up to isomorphism, including isolated vertices. The class has bounded merge-width exactly when these bases have bounded average degree for each fixed test. The bound can depend on the test.

Theorem 1 constructs a merge sequence from this condition. Section 8 proves the equivalence with bounded flip-width and with bounded expansion of every weakly sparse transduced class, as asked in [Conjecture 1.17 of Dreier and Toruńczyk](https://arxiv.org/abs/2502.18065v2). Corollary 1 also gives two equivalent criteria.

- Every test image has linear neighborhood complexity.
- For each test, its outputs containing no four-cycle have bounded average degree.

All implications are proved in [the manuscript](main.tex). In the forward direction a locality argument on a chosen flip bounds distances along output edges after discarding a bounded number of vertices. Applying this to a fixed shallow-minor model bounds its average degree. For the ordinary-density criterion a selection of stars either gives a four-cycle-free subgraph directly or yields a biclique supporting affine point-line incidences. Two unary marks recover the selected subgraph by a single fixed test.

## Construction

The algorithm takes the graph order, a random-access adjacency matrix, and a positive binary radius $r$ on a most-significant-digit-first stream without leading zeros. It stops reading at the delimiter or on reaching $n$. The word RAM uses $\Theta(\log(n+2))$-bit words with a sufficiently large fixed constant. For each fixed $r$ the construction takes $O_{\mathcal C,r}(n^3)$ word operations on a class satisfying the density condition. It requires no class membership test, density caps or game strategy.

A transition counts the old parts reached in the new resolved graph, including the starting part. Any number of parts may merge simultaneously. The output records new part labels and newly resolved unordered pairs. Graphs of order zero or one have the trivial sequence of width one.

The main algorithm uses greedy samples. The hierarchy has depth $R=3r-3$, so at radius one it uses only the initial partition. For the constants $L,k$ in Sections 3 and 4, set $W=(k-1)(4k-1)$. The width bound is

$$
\max\left\{L(k-1),\ 1+2W\sum_{j=0}^{3r-3}W^j\right\}.
$$

The proof replaces a history edge by at most three current disagreements. On the last edge only the destination part matters, so the current and previous disagreement lists suffice. For a single graph, Corollary 2 bounds the output width in terms of $r$ and flip-width at radius $s_r=2^{3r}-6$, or merge-width at radius $2s_r$. These are larger-radius comparisons.

## Fewer transitions and rounds

For integers $b,n\ge2$ the following bounds each allow at most $1+\lceil\log_b n\rceil$ steps. The constants depend only on the class and the positive radius.

| Construction | Resource |
| --- | --- |
| Simultaneous merge sequence | Width $O_{\mathcal C,r}(b^{3r-2})$ |
| Reversing a sequence built at radius $2r$ | $O_{\mathcal C,r}(b^{6r-2})$ colors |
| Direct flip-game strategy | $O_{\mathcal C,r}(b^{2r-1})$ colors |

Theorem 2 separates the split threshold from the support threshold. It constructs a short list by minimizing an integer-weighted sum, tests at most $\lfloor k/m_0\rfloor$ subsets of a list of length $m_0$, and falls back to greedy sampling if necessary. With $b$ on a separate binary stream the sequence construction costs $O_{\mathcal C,r}(n^3+\log(b+2))$ word operations. The game bound concerns a strategy and counts announcements along a play.

Half-graphs give matching orders of growth for the number of steps at sufficiently large fixed budgets. The optimal powers of $b$ at larger radii and a bound on the number of old parts merged into each new part are separate questions.

## Finite verification

Run [verify.py](verify.py) with Python 3.8 or later and the standard library, with assertions enabled.

~~~sh
python3 -I -B -W error verify.py
~~~

A successful run ends with `PASS all finite controls`. The checks include the following.

- On all 64 labeled graphs of order four and radii one through three, unrestricted strict coarsenings and binary merges with minimal repairs yield the same optimum. Each radius has 52 graphs of width one and 12 of width two.
- The projection checks cover all 256 families on three coordinates and all ordered pairs of such families at truncation threshold two. The rectangle checks use independent reachability for every binary four-by-four matrix and the maximal agreement groups of each representative pair.
- The trial driver runs on all labeled graphs through order five at radii one and two. It returns immediately below order two. For accepted nontrivial inputs it decodes part labels and pair increments from scratch, tests unresolved cells and transition costs, and checks the terminal all-pairs merge. Further examples exercise separate thresholds, aborts, batch expiry, reversals and the two disagreement lists.
- For small marked graphs, locality colors are compared with full extension types at ranks one and two. Finite flip games check the light-center count. Selected four-cycle-free outputs exercise vertex discards, three-step detours and depth-one branch paths.
- The sparsification checks include small cuts, both outcomes of a star-selection step, the affine construction for primes 2, 3, 5 and 7, and decoding marked subgraphs of the complete graph on four vertices.
- The sampler checks scaled integer weights, good-block hits, candidate limits and both fallback cases. The game checks reconstruct grouping vectors, build local announcements and test the next-ball inclusion. The path and half-graph controls test the common-word count and the two lower-bound arguments.

These are finite tests of the arguments. The script uses direct enumeration and does not implement the optimized RAM data structures or certify the asymptotic bounds. The tree family is proved in the manuscript.

## Lean 4 formalization

The accompanying release archive `dense-bounded-expansion-merge-width-conj117-lean4-v111.tar.gz` formalizes the fourteen numbered results of the manuscript (Theorems 1–2, Corollaries 1–2, Lemmas 1–7, and Propositions 1–3) under the namespace `MW`, using Lean 4.35.0 and Mathlib. For Theorem 1, `MW.constructorBinary` executes on an indexed bytecode interpreter, with the $2048n^3$ initialization cost of the pair-decoding lookup table added analytically to `machineCost` rather than expanded into heap-initialization instructions. For Theorem 2, `MW.buildFromHeap` runs table serialization and the inner scan kernel in the instruction model while accounting for stream reads, parameter preparation, and merge-sort or candidate-list scans at the level of indexed word arrays and lists, without claiming that the two-stream controller is compiled into a single flat instruction vector. See `SCOPE.md` and `ACCOUNTING.md` inside the archive for the statement correspondence and accounting boundaries.

Because the archive unpacks directly into the current directory, extract it into a fresh subdirectory before checking its checksums and stored proof audit:

~~~sh
mkdir -p lean4 && tar -xzf dense-bounded-expansion-merge-width-conj117-lean4-v111.tar.gz -C lean4 && (cd lean4 && shasum -a 256 -c SHA256SUMS && python3 -W error -IB audit.py && python3 -W error -IBO audit.py)
~~~

Running `bash replay.sh` inside a working copy reproduces a full Lean 4.35.0 kernel and Nanoda check from source.

## Citation and license

[CITATION.cff](CITATION.cff) gives the software citation and preferred preprint citation. The work is licensed under [Creative Commons Attribution 4.0 International](LICENSE).

## AI Disclosure

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript and the Lean 4 formalization scope, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, Lean 4 formalization, verification scripting, and manuscript drafting.
