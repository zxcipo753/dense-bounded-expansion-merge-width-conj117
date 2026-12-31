# A Density Characterization of Bounded Merge-Width and a Cubic-Time Construction

**Qian Peng and Peiwei Wu**  
December 30, 2026 · [Zenodo collection](https://doi.org/10.5281/zenodo.25786679) · [Manuscript source](main.tex) · [Repository](https://github.com/zxcipo753/dense-bounded-expansion-merge-width-conj117)

Correspondence goes to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au).

The [earlier public version (1.0.1)](https://doi.org/10.5281/zenodo.25788096) appeared under the title *Bounded Merge-Width from Depth-One Density Bounds on Once-Subdivided Outputs of First-Order Transductions*.

## Result

For every fixed first-order transduction without copying, consider all graphs $F$ whose once-subdivisions occur as outputs. Bounded average degree of these graphs, with a separate bound for each transduction, characterizes bounded merge-width. The reverse direction from density proves implication $(3)\Rightarrow(1)$ in [Conjecture 1.17 of Dreier and Toruńczyk](https://arxiv.org/abs/2502.18065v2). The condition follows by taking just the once-subdivided outputs in the weakly sparse image criterion and looking at their depth-one minors.

[Theorem 1](main.tex) gives a deterministic construction. For each fixed integer $r\ge1$ and each class $\mathcal C$ satisfying the condition, the algorithm takes $O_{\mathcal C,r}(n^3)$ word operations on an adjacency matrix and returns a merge sequence of radius-$r$ width $O_{\mathcal C,r}(1)$. It takes only the graph and $r$ as input. On a single graph, the output width is bounded in terms of $r$ and the flip-width at radius $2^{3r+2}-6$. The comparison uses a larger radius than the output.

For a translinear class the previous [Theorem 9.2](https://arxiv.org/abs/2611.06804v1) gave width $O_{\mathcal C,r}(\log^{12r+4} n)$. Section 7 discusses the related [linear trace argument](https://github.com/Dugongue/MathProofs/tree/main/SeeseBalance) and the [public proof relating the flip game and merge-width](https://lefttosolve.com/p/arxiv-2502.18065). The density-to-sequence proof in Sections 1–6 includes the combinatorial estimates it uses.

## Lean 4 companion

The companion to version 1.0.4 is `merge-width-lean4-e2e-v104.tar.gz`. It covers the eleven numbered results and 35 groups of mathematical claims. The development uses finite first-order formulas, arbitrary unary markings and exact induced subdivisions on selected vertices. It proves the class equivalences for tests without copying. A separate trace bound handles finitely many tagged copies.

The ordinary word-RAM program starts with the graph order, adjacency matrix and a positive binary radius. Its output records the new part labels and newly resolved pairs. The sampling and bucket preparation bounds have respective coefficients 10,000 and 12,000. The full bound is $9+c n^3$ instructions with $c$ fixed before the input graph for each class and radius. See `SCOPE.md` for the statement correspondence and `ACCOUNTING.md` for the machine model.

For a read-only check, extract the archive into a clean directory named `bundle` alongside this manuscript directory (`upstream`). The regression check also needs the separate reference library in a sibling directory named `stage1_seed`. From `bundle`, run

~~~sh
shasum -a 256 -c SHA256SUMS
python3 -IB -W error scope_audit.py ../upstream/main.tex
python3 -O -IB -W error scope_audit.py ../upstream/main.tex
python3 -IB -W error regression.py ../stage1_seed
python3 -O -IB -W error regression.py ../stage1_seed
~~~

The scope check verifies file integrity and the index of statements. The regression check compares the earlier sources and declaration transcripts. The finite checks below use assertions and require ordinary Python execution.

## Construction and bounds

The grouped projection proof now deletes one column at a time. Landmark samples are selected greedily. Each past resolution is witnessed by at most three current disagreements, replacing the earlier bound of fifteen. The width estimate is

$$
\max\left\{L(k-1),\ \sum_{j=0}^{3r}\big((k-1)(4k-1)\big)^j\right\}.
$$

Sections 2 and 3 define the constants $L$ and $k$. Section 6 gives the algorithm and its cost. Section 7 adds a characterization by the average degree of $K_{2,2}$-free outputs, the single-graph guarantee, and a trade-off between the number of steps and the resources allowed.

For a sufficiently large width budget $K$, the construction takes $O_{\mathcal C,r}(1+\log n/\log K)$ simultaneous transitions. The same order holds for the number of rounds of the radius-$r$ flip game with $K$ colors, using the construction at radius $2r$. Half-graphs give matching lower bounds in order of growth. One transition can merge arbitrarily many parts, so the extra valency bound in [short merge-width](https://arxiv.org/abs/2602.23867v1) remains a separate issue.

More precisely, $1+\lceil\log_b n\rceil$ steps suffice with width $O_{\mathcal C,r}(b^{6r})$ or palette size $O_{\mathcal C,r}(b^{12r})$. The faster-shrinkage variant tries up to $2^b$ additional candidate samples per sampling step. Its construction time is cubic for fixed $b$ on the class. The main algorithm uses only the greedy sample.

## Finite checks

Run [verify.py](verify.py) from this directory with Python 3.8 or later, assertions enabled, and the standard library.

~~~sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB -W error verify.py
~~~

A successful run ends with `PASS all finite controls`. The program uses direct enumeration and a fixed seed for sampled graphs.

- The unrestricted merge search and the binary search with minimal repairs agree on every labeled four-vertex graph at radii one through three. At each radius, 52 graphs have width one and 12 have width two. An independent width-one test agrees with the search.
- The projection checks use all families on three coordinates and all ordered pairs of such families at truncation threshold two. For binary four-by-four matrices the script tests the default choice by separate reachability calculations for the maximal agreement groups.
- Small landmark instances exercise failed trials, support counts, greedy samples, batch expiry, diagonal disagreements and the reversal example of Section 8. The script tries the construction on all labeled graphs through five vertices at radii one and two.
- The final checks include equal-word reconstruction on a six-vertex path and the one-step half-graph arguments on four vertices per shore. The game test uses one and two colors.

The script does not implement the optimized data structures of Section 6. The general statements, running time and tree example are proved analytically.

## Citation and license

[CITATION.cff](CITATION.cff) contains the software citation and a preferred preprint citation. The [archive metadata](.zenodo.json) describes the manuscript. The license is [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, reviewed and revised the manuscript and the Lean 4 formalization scope, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, Lean 4 formalization, and manuscript drafting.
