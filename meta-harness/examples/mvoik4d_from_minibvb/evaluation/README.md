# Independent scoring of Core-20 replays

On the same 20 scenes, the gated replay improved Deform in six scenes, tied in thirteen and regressed in one relative to frozen v2. Relation improved in four scenes, tied in twelve and regressed in four.

| Historical replay | Relation ↑ | Deform ↑ |
|---|---:|---:|
| Mini-BVB | 6.60 ± 0.04 | 7.11 ± 0.02 |
| AHa-3D | 6.80 ± 0.07 | 7.20 ± 0.04 |
| Harness4D frozen v2 | 6.92 ± 0.13 | 7.34 ± 0.07 |
| Harness4D gated replay | 6.91 ± 0.12 | 7.43 ± 0.09 |

**Cohort and versions.** These scores describe archived development assets. For each scene the gated run started from the same frozen v2 asset. Source-view and geometry checks selected an edited asset in 15 scenes and retained the parent in five. The five retained scenes produced identical per-view judge scores at each matched seed. This comparison measures the replay edits on Core-20. A benchmark of the released package would require fresh generations.

**Scoring.** The judge saw 16 chronological observations of the source and 16 from each of four rendered views, presented as five contact sheets without method labels. For each view it gave two integer scores from 0 to 10. Relation measures agreement with the observed interactions between objects. Deform measures agreement with the visible shape changes. Both are visual judgments. The judge ran with sampling at temperature 0.3 and top-p 0.9. The CSV records the seed used for each scene and round. [Judge checkpoint and revision](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)

**Aggregation.** Each round weights the four views and 20 scenes equally. The table gives the mean and sample standard deviation of the three round means. For the scene counts, the script averages all twelve matched view-round differences within each scene before taking its sign. One scene remains one observation for that comparison.

The script checks the [frozen scene list](./core20.json), all four views, and matched seeds across methods. Run from the repository root to reproduce the table from the [960 per-view records](./judge_scores.csv).

```bash
python meta-harness/examples/mvoik4d_from_minibvb/evaluation/summarize.py
```
