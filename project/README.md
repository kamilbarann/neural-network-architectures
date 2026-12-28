# REINVENT4

We studied how reinforcement learning changes the samples a molecular generator produces. The [notebook](REINVENT4_tutorial.ipynb) starts with a small recurrent network trained from scratch, then examines four pretrained generators. All figures and tables are saved in the notebook.

## Four generators, four tasks

Reinvent generates a complete molecule. LibInvent adds groups to a fixed scaffold, LinkInvent connects two fragments, and Mol2Mol starts from a reference molecule. Each conditional model saw one fixed input. The useful comparison is how each model changed on its own task.

![Mean QED before and after reinforcement learning for Reinvent, LibInvent, LinkInvent and Mol2Mol. All four means increased.](figures/generator-comparison.png)

Each row compares **96 attempts before training with 96 fresh attempts afterwards**. The runs used 30 reinforcement learning steps on CPU with one training seed.

| Generator | Mean QED | Valid samples | Unique among valid | Internal diversity |
|---|---:|---:|---:|---:|
| [Reinvent](four_generator_results/reinvent/evaluation_summary.csv) | 0.602 → 0.736 | 94 → 96 | 100% → 100% | 0.889 → 0.893 |
| [LibInvent](four_generator_results/libinvent/evaluation_summary.csv) | 0.267 → 0.728 | 65 → 93 | 100% → 95.7% | 0.855 → 0.801 |
| [LinkInvent](four_generator_results/linkinvent/evaluation_summary.csv) | 0.506 → 0.744 | 93 → 95 | 98.9% → 54.7% | 0.767 → 0.653 |
| [Mol2Mol](four_generator_results/mol2mol/evaluation_summary.csv) | 0.450 → 0.643 | 67 → 93 | 83.6% → 98.9% | 0.709 → 0.685 |

QED estimates drug-likeness from molecular properties. It cannot establish biological activity or safety. Mean QED includes invalid attempts at zero. Uniqueness counts distinct canonical molecules among valid samples. Internal diversity measures the mean pairwise Tanimoto distance between fingerprints of distinct valid molecules.

### Why the mean can be misleading

**LinkInvent repeated more molecules.** Of 93 valid samples before training, 92 were distinct. After training, only 52 of 95 were distinct. The [training curve and evaluation histogram](figures/linkinvent.png) show the shift in scores. The [before](four_generator_results/linkinvent/before.csv) and [after](four_generator_results/linkinvent/after.csv) samples show the repetitions.

**Mol2Mol returned fewer invalid samples.** Its mean QED across all attempts rose by 0.193. Among valid samples alone, the change was only 0.019, from 0.645 to 0.664. Mean similarity to the reference fell from 0.519 to 0.428.

The notebook reports bootstrap intervals for the change in mean QED. For LinkInvent, the observed change was +0.238 with a 95% interval of +0.189 to +0.281. This interval covers sampling variation for two fixed models. Measuring variation across training seeds would require independent runs.

## What the small GRU learned

We trained a small recurrent network with a gated recurrent unit (GRU) to predict the next token in 35 example SMILES strings. We then sampled from the network and updated a copy with reinforcement learning. This model is separate from the four pretrained generators.

![Token negative log-likelihood drops quickly and levels off during 220 training updates on the small corpus.](figures/gru-training.png)

The [recorded run](tutorial_outputs/toy_comparison.csv) illustrates memorization. After [35 updates](tutorial_outputs/toy_rl_trace.csv), all 96 samples were valid, but they represented only 31 distinct molecules. Every one of those 31 appeared in the training corpus.

## Inspect the results

- The [combined CSV](four_generator_results/all_generator_comparison.csv) includes both QED denominators and the task-specific checks.
- Each [generator directory](four_generator_results/) contains sample tables, a training history, configuration files, a manifest, timings and logs. Paths in the saved configurations are relative to `project/`. The logs omit user and machine details.
- The [small-model outputs](tutorial_outputs/) include the training trace, sample table and manifest. The [earlier playground](REINVENT4_playground.ipynb) covers a separate Reinvent experiment.

**Checkpoint warnings.** REINVENT4 reported invalid internal hashes for the [Reinvent prior](four_generator_results/reinvent/before.log), [LibInvent prior](four_generator_results/libinvent/before.log) and [LinkInvent agent](four_generator_results/linkinvent/after.log). The runs completed and produced the tables above. The original weights are outside this repository, so the cause of the warnings remains unresolved.

## Run the notebook

To read the recorded results, open [REINVENT4_tutorial.ipynb](REINVENT4_tutorial.ipynb) directly on GitHub. To run it locally with Python 3.11 and uv, start at the repository root.

```bash
cd project
uv sync --locked
uv run --locked jupyter lab REINVENT4_tutorial.ipynb
```

Use the project kernel and keep the working directory at `project/`. By default the notebook trains the small GRU locally, reads the four recorded experiments and writes their summary CSVs. Both `DOWNLOAD_OFFICIAL` and `RERUN_OFFICIAL` default to `False`. Reading the recorded runs requires no pretrained weights.

The [standalone runner](tutorials/four_generators.py) and the notebook's optional rerun mode write new experiments under `runs/`. Local weights, checkpoints and new run directories are ignored by Git.
