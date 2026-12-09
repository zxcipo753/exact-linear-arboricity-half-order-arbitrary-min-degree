# Exact linear arboricity above half the order with arbitrary minimum degree

December 9, 2026.

Peiwei Wu · [ORCID 0009-0008-3096-1669](https://orcid.org/0009-0008-3096-1669)  
Qian Peng, corresponding author · [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au) · [ORCID 0009-0009-2486-2485](https://orcid.org/0009-0009-2486-2485)

[Read the manuscript](exact-linear-arboricity-half-order-arbitrary-min-degree.pdf) · [LaTeX source](exact-linear-arboricity-half-order-arbitrary-min-degree.tex)

For each fixed $\xi>0$, a sufficiently large simple graph on $n$ vertices with maximum degree $\Delta\ge(1/2+\xi)n$ satisfies $\operatorname{la}(G)\le\lceil(\Delta+1)/2\rceil$, with arbitrary minimum degree. More generally, for fixed $K$ and $\eta>0$, the bound holds for sufficiently large $\Delta$ if $n\le K\Delta$ and every nonempty bipartite subgraph has minimum degree at most $(1-\eta)\Delta$.

Theorem A uses published results for ordinary expanding pieces. Theorem B allows bipartite pieces with bounded shore imbalance after assigning exceptional vertices. Its bipartite packing and decomposition steps use Corollaries 6.3 and 1.7 of [Granet’s preprint](https://arxiv.org/abs/2209.02988). The full positive-density problem and the unrestricted maximum-degree-seven case remain open.

## Build and verification

From the release directory, build the manuscript with Tectonic and run the finite checks with standard-library Python 3 on macOS or Linux.

```sh
tectonic -X compile exact-linear-arboricity-half-order-arbitrary-min-degree.tex
OMP_NUM_THREADS=1 python3 probe_r4_track2.py
```

The program requires Python assertions, uses fixed seeds, and reports elapsed time and peak resident memory. It enforces a one-second runtime and a 50,000,000-byte peak-memory limit. Its checks cover single- and multi-shift regular completions, restored paths on unequal shores, endpoint budgets, dummy vertices, rational random-walk weights and Hamilton decompositions of complete augmentations. A supplied 48-vertex graph certifies a partition of 264 edges into six linear forests. The paper gives the analytic proofs of the asymptotic results.

## Citation and licensing

The preferred citation and author identifiers are in [CITATION.cff](CITATION.cff). The manuscript, figures and documentation are licensed under CC BY 4.0. The verification code is licensed under MIT. [License terms](LICENSE).
