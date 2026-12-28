# Neural Network Architectures

A team project on molecular generation and three PyTorch labs at AGH University of Krakow.

## REINVENT4

How much variety does a generator retain when we reward a single property? We compared four pretrained generators before and after 30 steps of reinforcement learning. Each evaluation used 96 fresh samples.

The clearest trade-off appeared in **LinkInvent**. Its mean QED score rose from **0.506 to 0.744**, but the number of distinct molecules fell from **92 to 52**. The model produced more valid samples and repeated itself more often.

![LinkInvent training reward across 30 steps and the distribution of QED scores on fresh samples before and after training.](project/figures/linkinvent.png)

*The [notebook](project/REINVENT4_tutorial.ipynb) plots training batches on the left and separate evaluation samples on the right. Invalid attempts count as zero. QED is a heuristic for drug-likeness.*

The [project report](project/README.md) compares validity, uniqueness and diversity across the four runs. It also covers the small GRU we trained from scratch, the limits of a single training seed and the warnings in the recorded logs. The [results table](project/four_generator_results/all_generator_comparison.csv) contains the unrounded measurements.

## PyTorch labs

| Lab | Notebook | Experiments |
|---|---|---|
| 01 | [Convolutional architectures](lab01/lab_1.ipynb) | Bird retrieval with ConvNeXt-T and [nine CNN variants on Imagenette](results/imagenette.csv) |
| 02 | [Transformers and attention](lab02/lab_2.ipynb) | Intent classification, semantic search, retrieval-augmented generation and [six encoder variants](results/nrc.csv) |
| 03 | [Autoencoders](lab03/lab_3.ipynb) | Denoising, masked reconstruction, sparse representations and U-Net segmentation |

### How fine-tuning changes image retrieval

On CUB-200-2011, **precision@5 rose from 46.0% to 78.7%** after five epochs of fine-tuning ConvNeXt-T. Each of the 5,794 test images served as a query against 5,994 training images. Retrieval ranks the images by cosine similarity. A match counts when the birds belong to the same species.

![Two t-SNE projections of CUB test images. After fine-tuning, groups such as warblers, sparrows and gulls form more distinct clusters.](results/cub-embeddings.jpg)

*The [original projections](lab01/lab_1.ipynb) highlight ten groups of birds. The legend counts species in each group. Each panel fits t-SNE separately, so positions are only meaningful within a panel.*

| CUB-200-2011 | ImageNet weights | After fine-tuning |
|---|---:|---:|
| Precision@1 | 55.0% | **82.7%** |
| Precision@5 | 46.0% | **78.7%** |

For classification across 200 species, a linear probe on frozen features reached 76.1% accuracy. Fine-tuning the backbone and classification head reached 85.8%. The notebook evaluates on the test split after each epoch.

### From ResNet to ConvNeXt

The largest single gain on Imagenette came from changing the training recipe. With the same 4.14 million parameters, the ResNet went from **76.6% to 84.9%** validation accuracy after switching to AdamW, cosine decay with warm-up, label smoothing and RandAugment.

![Validation accuracy for the nine CNN variants. The inverted bottleneck reached 88.4%.](results/imagenette-notebook.jpg)

*Final chart from [Lab 01](lab01/lab_1.ipynb). The axis starts at 60%. [Compare accuracy and throughput](results/imagenette.png).*

Each variant builds on the previous one. The inverted bottleneck reached **88.4%** at 835 images/s. ConvNeXt-Femto processed **1,898 images/s** at 83.5%. The [results table](results/imagenette.csv) also reports parameters and multiply–accumulate counts.

The runs used 224 × 224 images and 20 epochs. Throughput measures forward, backward and optimizer steps on a synthetic batch of 128 images after warm-up. It excludes data loading and evaluation.

### Transformer encoders

On the English MASSIVE split, linear probes reached 86.6% intent accuracy with leaf-mt embeddings and 87.7% with Harrier. Fine-tuning leaf-mt for five epochs reached **88.47%** across 60 intents. The [notebook](lab02/lab_2.ipynb) uses the 2,974 test examples for evaluation throughout training.

A separate experiment trained six small encoders from scratch on the 13-class nRC sequence classification task. Test accuracy rose from **84.7%** for the BERT baseline to **88.3%** with a mix of sliding-window and global attention.

![Test accuracy across six nRC encoder variants. Sliding window attention reached 88.3%.](results/nrc-notebook.jpg)

*Final comparison from [Lab 02](lab02/lab_2.ipynb). The axis starts at 75%. [Compare the changes in epoch time](results/nrc.png).*

The [six runs](results/nrc.csv) used 30 epochs each. Removing padding outside attention reduced median training time per epoch by **32%** relative to the mean-pooling model, with test accuracy moving from 87.6% to 87.5%. The recorded run used padded attention because variable-length FlashAttention was unavailable.

Both architecture comparisons report one recorded run per configuration. The stepwise changes depend on the order in which the modifications were introduced.

### Upsampling a constant input

Can a decoder produce a pattern when every input pixel is the same? [Lab 03](lab03/lab_3.ipynb) applies three successive upsampling layers to a constant 4 × 4 input. The transposed convolutions produce visible repeating patterns, while nearest-neighbour interpolation followed by convolution gives a smoother interior.

![Four untrained upsampling methods applied to identical constant inputs. Repeated patterns appear in the two transposed convolutions and, more faintly, in pixel shuffle.](results/upsampling.png)

This CPU example uses random positive weights with seed 0. Each panel shows the mean across eight output channels, scaled independently. The [Lab 03 notebook](lab03/lab_3.ipynb) contains the implementation and checks.

## Run a lab

Each lab has its own Python 3.12 environment. With uv installed, run the following from the repository root, substituting the desired lab directory and notebook name.

```bash
cd lab01
uv sync --locked
uv run --locked jupyter notebook lab_1.ipynb
```

Skip the Colab-only `!pip install` cells when using uv. For Colab, upload the corresponding `requirements.txt` and, for Lab 01, [datasets.py](lab01/datasets.py). Datasets and pretrained weights download on first use. Full training is best run on a GPU.

### Rebuild the lab figures

From the repository root, use the [plotting script](results/plot.py) to regenerate the two CSV files, the separate throughput and timing comparisons, and the original CUB projection from saved notebook outputs. The two bar charts above are the last saved JPEG outputs in the Lab 01 and Lab 02 notebooks.

```bash
uv run --locked --project lab01 python results/plot.py
```

For the upsampling figure, run this in the Lab 03 notebook after defining `upsample`, with `lab03/` as the working directory.

```python
from runpy import run_path

run_path("../results/plot.py")["plot_upsampling"](upsample)
```
