# Harness4D manuscript revision

**Harness4D: Closed-Loop 4D Perception, Topological Verification, and Meta-Harness Refinement for Agentic Monocular Real2Sim**

Hao Lou and Chengyu Zhang contributed equally. Both authors are affiliated with Shanghai Jiao Tong University.

[Read the revised manuscript](./Harness4D.pdf) · [Download the LaTeX submission package](./Harness4D_arxiv.tar.gz) · [View the public arXiv version history](https://arxiv.org/abs/2612.08678)

## Reading the results

| Figure | Evaluation | Where to look |
| --- | --- | --- |
| 2 | Reconstruction and harness evolution | The verifier sends diagnostics back to the coding agent. Paired runs determine whether to keep a harness edit. |
| 3 | Drive-20, 20 paired clips | Four-view masked PSNR gains average 0.69 dB over Mini-BVB. The per-clip bars show the gains and losses, with residual penetration marked for four clips. |
| 4 | Core-20, six ablation branches | Global exposure reduces foreground color error from 24.31 to 20.46, while background RGB error rises from 0.319 to 25.638. The gated branch records 21.88 and 0.341, respectively. |
| 9 | MuJoCo stress tests | All four illustrated trials fail the passive-motion test. The columns connect each contact failure to the collision mesh and rollout. |

## Build the PDF

Extract the archive into an empty directory. It contains the root manuscript, the BibTeX database and compiled bibliography, and the nine figures used in the paper.

```sh
mkdir harness4d-paper
tar -xzf Harness4D_arxiv.tar.gz -C harness4d-paper
cd harness4d-paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The resulting file is `main.pdf`.
