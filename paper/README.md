# Harness4D manuscript revision

**Harness4D: Closed-Loop 4D Perception, Topological Verification, and Meta-Harness Refinement for Agentic Monocular Real2Sim**

Hao Lou and Chengyu Zhang contributed equally. Both authors are affiliated with Shanghai Jiao Tong University.

[Read the revised manuscript](./Harness4D.pdf) · [Download the submission ZIP](./Harness4D_arxiv.zip) · [View the public arXiv version history](https://arxiv.org/abs/2612.08678)

## Submission abstract

A gripper can appear to grasp an object in a video even when its reconstructed jaws pass through the object in 3D. Harness4D addresses this ambiguity when converting a single RGB video into an editable, animated Blender scene. A coding agent uses object tracks and depth estimates to reconstruct how objects move through contact and occlusion. It then checks the resulting animation: where do meshes intersect, does a hidden object reappear at the right time, and do the rendered outlines match the video? These checks identify which objects and frames need revision. Across scenes, a second loop tests proposed changes to the reconstruction procedure against the previous version on the same clips, so that an edit that improves appearance can be rejected if it introduces collisions. On 20 Drive-20 clips, Harness4D reduces the mean fraction of frames with inter-object penetration from 78.23% for Mini-BVB to 9.48%, while improving four-view masked PSNR by 0.69 dB. On the separate Core-20 set, screening refinements reduces penetration from 12.66% to 8.75% while preserving the ungated model's four-view CLIP score.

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
unzip Harness4D_arxiv.zip -d harness4d-paper
cd harness4d-paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The resulting file is `main.pdf`.
