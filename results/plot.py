"""Build the README figures from notebook outputs and the Lab 03 upsampling example."""

import base64
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, TEAL, ORANGE = "#2851a3", "#007669", "#ac491f"
INK, MUTED, GRID = "#162d42", "#475e73", "#dde5ee"


def read_cells(lab):
    path = HERE.parent / f"lab{lab:02d}" / f"lab_{lab}.ipynb"
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def read_steps(cells, dataset):
    """Use printed values at the end of training, keeping the notebook's rounding."""
    rows = []
    for cell in cells:
        outputs = cell.get("outputs", [])
        log = "".join("".join(o.get("text", [])) for o in outputs)
        header = re.search(r"^(\d+)\. (.+?): ([\d.]+)M parameters,", log, re.MULTILINE)
        if not header:
            continue
        step, label, params = header.groups()
        row = {"step": int(step), "change": label, "parameters_m": float(params)}
        if dataset == "imagenette":
            final = re.search(r"epoch\s+20/20 .*?val accuracy ([\d.]+)%", log)
            row.update(
                validation_accuracy_pct=float(final[1]),
                gmacs=float(re.search(r"([\d.]+) GMACs", log)[1]),
                images_per_second=int(
                    re.search(r"training speed (\d+) images/s", log)[1]
                ),
            )
        else:
            delta = re.search(r"training time ([+-]\d+)%", log)
            row.update(
                test_accuracy_pct=float(re.search(r"test accuracy ([\d.]+)%", log)[1]),
                epoch_time_change_pct=int(delta[1]) if delta else None,
            )
        rows.append(row)
    expected = 9 if dataset == "imagenette" else 6
    if [r["step"] for r in rows] != list(range(1, expected + 1)):
        raise ValueError(f"Expected {expected} complete runs for {dataset}")
    with (HERE / f"{dataset}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def save(fig, name):
    fig.savefig(
        HERE / f"{name}.png", dpi=150, facecolor="white", metadata={"Software": None}
    )
    plt.close(fig)


def comparison(rows, dataset):
    cnn = dataset == "imagenette"
    names = [f"{r['step']}. {r['change']}" for r in rows]
    scores = [
        r["validation_accuracy_pct" if cnn else "test_accuracy_pct"] for r in rows
    ]
    cost = [r["images_per_second" if cnn else "epoch_time_change_pct"] for r in rows]
    titles = (
        ("Validation accuracy", "Training throughput")
        if cnn
        else ("Test accuracy", "Change in epoch time")
    )
    subtitles = (
        ("Imagenette  ·  epoch 20", "Images per second  ·  model only")
        if cnn
        else ("nRC  ·  epoch 30", "Median time vs. previous step")
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 1.52 + 0.435 * len(rows)))
    fig.subplots_adjust(
        left=0.282,
        right=0.975,
        top=1 - 1.0 / fig.get_figheight(),
        bottom=0.45 / fig.get_figheight(),
        wspace=0.19,
    )
    for ax, title, caption in zip((a, b), titles, subtitles):
        ax.set_title(title, fontsize=15, color=INK, loc="left", weight="bold", pad=36)
        ax.annotate(
            caption,
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, 11),
            textcoords="offset points",
            color=MUTED,
            fontsize=11,
        )
        ax.spines[:].set_visible(False)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks(range(len(rows)), names if ax is a else [])
        ax.tick_params(length=0, pad=9, labelsize=11, colors=MUTED)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        for y in range(len(rows)):
            ax.axhline(y, color="#eff2f7", zorder=0)
    ticks = [75, 80, 85, 90] if cnn else [83, 85, 87, 89]
    a.set_xticks(ticks, [f"{t}%" for t in ticks])
    a.set_xlim(ticks[0], 91.8 if cnn else 89.9)
    for y, score in enumerate(scores):
        best = score == max(scores)
        color = TEAL if best else BLUE
        a.scatter(score, y, marker="D" if best else "o", color=color, s=72, zorder=3)
        a.annotate(
            f"{score:.1f}%",
            (score, y),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            color=color,
            weight="bold",
            size=11,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
        if best:
            a.get_yticklabels()[y].set(color=TEAL, weight="bold")
    if cnn:
        b.set_xlim(0, 2410)
        b.set_xticks([0, 500, 1000, 1500, 2000])
    else:
        b.set_xlim(-44, 28)
        b.set_xticks([-40, -20, 0, 20], ["−40%", "−20%", "0%", "+20%"])
        b.axvline(0, lw=1.5, color=MUTED)
    for y, value in enumerate(cost):
        color = BLUE if cnn else (TEAL if (value or 0) < 0 else ORANGE)
        if value is not None:
            b.barh(y, value, height=0.43, color=color)
        if cnn:
            text = f"{value:,}"
        else:
            text = "Baseline" if value is None else (f"{value:+d}%" if value else "0%")
        negative = (value or 0) < 0
        b.annotate(
            text,
            (value or 0, y),
            xytext=(-6 if negative else 6, 0),
            textcoords="offset points",
            ha="right" if negative else "left",
            va="center",
            color=INK,
            fontsize=11,
        )
    save(fig, dataset)


def plot_upsampling(upsample):
    """Run after defining upsample in Lab 03. Follow the notebook's seed and layer order."""
    import torch
    from torch import nn

    methods = [
        ("transposed", "Transposed conv 2 × 2"),
        ("transposed_3x3", "Transposed conv 3 × 3"),
        ("interpolation", "Nearest + conv"),
        ("pixel_shuffle", "Pixel shuffle"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.65))
    fig.subplots_adjust(left=0.022, right=0.978, bottom=0.055, top=0.85, wspace=0.095)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(0)
        for ax, (kind, label) in zip(axes, methods):
            layers = nn.Sequential(*(upsample(kind, 8, 8) for _ in range(3)))
            for p in layers.parameters():
                nn.init.uniform_(p, 0, 1)
            field = layers(torch.ones(1, 8, 4, 4))[0].mean(dim=0)
            ax.imshow(field.numpy(), cmap="viridis", interpolation="nearest")
            ax.set_title(label, fontsize=13, weight="bold", color=INK, pad=12)
            ax.axis("off")
    save(fig, "upsampling")


if __name__ == "__main__":
    vision = read_cells(1)
    comparison(read_steps(vision, "imagenette"), "imagenette")
    comparison(read_steps(read_cells(2), "nrc"), "nrc")
    # Keep the original pair of t-SNE projections exactly as rendered in Lab 01.
    (cell,) = (c for c in vision if "tsne_2d(X_test_ft)" in "".join(c["source"]))
    (image,) = (
        o["data"]["image/jpeg"]
        for o in cell["outputs"]
        if "image/jpeg" in o.get("data", {})
    )
    (HERE / "cub-embeddings.jpg").write_bytes(base64.b64decode(image))
