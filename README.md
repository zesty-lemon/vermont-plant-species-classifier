# Vermont Plant Species Classifier

Fine-grained image classification of **947 plant species found in Vermont**, using the [iNaturalist 2021](https://github.com/visipedia/inat_comp/tree/master/2021) dataset. The project trains ResNets from scratch and then tests a "VLM rescue" layer: when the CNN is unsure, Claude picks the answer from its top-5 candidates.

## Approach

- **Dataset:** the iNaturalist 2021 train and validation splits, filtered with US Census state-boundary shapefiles to species observed in Vermont. That leaves 947 classes, about 270k training images and 9,470 validation images (10 per class).
- **Models** (PyTorch): ResNet-50 and ResNet-101 trained from scratch (bottleneck blocks, as in He et al. 2015), plus a frozen-backbone ImageNet ResNet-50 transfer baseline.
- **Iterations:** a longer training schedule, stronger augmentation (random resized crop, rotation, colour jitter), early stopping and a cosine LR schedule.
- **VLM rescue:** if the margin between the ResNet's top two softmax scores falls below a threshold, the image and the top-5 labels go to Claude Sonnet 4.6, which must pick one of them. McNemar's test checks whether the change is significant.

## Results

Top-1 and top-5 accuracy on the Vermont validation set (947 classes):

| Model | Val top-1 | Val top-5 |
|---|---|---|
| ResNet-50, scratch, *mini* dataset | 9.7% | 27.5% |
| ResNet-50, transfer (frozen backbone) | 15.4% | 33.0% |
| ResNet-50, scratch (10 epochs) | 50.0% | 75.2% |
| ResNet-50, scratch (20 epochs) | 60.1% | 82.5% |
| ResNet-50, scratch + better augmentation | 60.5% | 82.0% |
| ResNet-50, scratch + augmentation + early stopping | 70.1% | 88.1% |
| **ResNet-101, scratch** | **71.9%** | **89.1%** |

- More data matters most. The mini dataset could not support training from scratch.
- Stronger augmentation cut the train/val overfitting gap from 23% to 4%.

**A key finding:** on low-confidence images, the trained ResNet beat the general-purpose VLM at every threshold tested. Each difference was statistically significant (McNemar p < 0.05). For a fine-grained task like this, a specialist model outperforms a general one:

| Margin threshold | Images sent to VLM | VLM fixed | VLM broke | Top-1: 71.4% → |
|---|---|---|---|---|
| 0.05 | 5.9% | 30 | 76 | 70.9% |
| 0.2 | 17.0% | 119 | 263 | 69.9% |
| 0.5 | 31.9% | 152 | 536 | 67.4% |

<img src="graphs_and_stats/ResNet101_Scratch_Trained/2021_train/ResNet101_Scratch_Trained_training_curves.png" width="600">

Full training histories and per-class reports are in [`experiment_results/`](experiment_results/) and [`graphs_and_stats/`](graphs_and_stats/).

## Running it

```bash
pip install -r requirements.txt
```

1. **Download the data.** This fetches the iNaturalist 2021 training and validation images and annotations, about 230 GB, into `../data/` next to the repository:
   ```bash
   python -m scripts.download_data          # add --mini for the small training split
   ```
2. **Train a model.** Run from the repository root:
   ```bash
   PYTHONPATH=models python -m models.model_evaluators.resnet_101_scratch_trained
   ```
   The other experiments use the same command with a different script from `models/model_evaluators/`: `resnet_50_scratch_trained`, `resnet_50_transfer`, `resnet_101_scratch_trained_national` or `vlm_rescue_experiment`.
3. **Run the demo.** `python image_classification_demo.py` classifies validation images interactively with the trained ResNet-101, with the VLM rescue layer as an option.
4. **VLM experiments.** Add `ANTHROPIC_API_KEY=...` to a `.env` file in the repository root.

Training uses CUDA, then Apple MPS, then falls back to CPU (`config/device_config.py`).

## Layout

```
config/              paths, device selection, VLM prompts
data/                state boundary shapefiles (images live in ../data)
models/
  model_definitions/   ResNet-50 / ResNet-101 / transfer architectures
  model_evaluators/    one train + evaluate script per experiment
  model_utils/         shared training and loading helpers
  trained_models/      saved ResNet-50 checkpoints
utils/               dataset loading, Vermont filtering, evaluation
scripts/             data download, dataset statistics graphs
experiment_results/  per-experiment reports and VLM rescue output
graphs_and_stats/    training curves, dataset statistics
image_classification_demo.py
```
