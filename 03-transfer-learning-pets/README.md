# Transfer learning on 37 pet breeds

How to get high accuracy from a few thousand photos, as real projects require. Three models on the same photos of 37 cat and dog breeds: a small CNN trained from scratch, a fine-tuned ResNet-50, and a frozen DINOv2 vision transformer. The best one runs in a local Gradio web demo.

**Result:** the frozen **DINOv2** with a new last layer reaches **94.3% test accuracy** (96.2% validation) after 44 seconds of training. Fine-tuned ResNet-50 reaches 93.7%. The same small CNN that got 92% on CIFAR-10 in lab 02 reaches only **41%** here when trained from scratch.

![The demo](outputs/gradio_demo.png)

## The basics: why transfer learning

Training a good image model from nothing needs a very large set of labelled photos. A real project often has a few hundred per class. **Transfer learning** starts from a model that has already learned to see from millions of photos, and teaches it only the new task.

A pretrained model has two parts:

- the **backbone**: almost all the layers. It turns a photo into a list of numbers (**features**) describing what's in it: edges, fur, eyes, shapes;
- the **head**: the last layer, which turns the features into one score per class.

We throw the old head away, put a new one for our 37 breeds, and train in two steps:

![Transfer learning in three steps](images/transfer_learning.png)

| Word | Meaning |
|---|---|
| **pretrained** | trained before, on another (bigger) dataset |
| **frozen** | the weights don't change during training |
| **fine-tuning** | letting the pretrained layers learn too, slowly, so they adjust to the new task |
| **ImageNet** | 1.28 million photos in 1,000 classes; the usual pretraining dataset |
| **ResNet-50** | a 50-layer CNN from 2015, still a standard baseline |
| **vision transformer (ViT)** | cuts a photo into small squares (patches) and lets every patch look at every other one (attention), instead of sliding filters |
| **DINOv2** | a ViT trained by Meta on 142 million photos **without labels** (self-supervised): it learned by comparing different crops of the same photo |
| **linear probe** | a frozen backbone plus one new linear layer: a test of how good the backbone's features are |

## The data

[Oxford-IIIT Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/): 7,349 photos of 37 breeds (12 cats, 25 dogs). The official "trainval" part (3,680 photos) is split into **3,311 for training** and **369 for validation** (about 10 per breed). The official **test** part (3,669 photos) is used once, at the end. Many breeds look alike, so this is a **fine-grained** task.

![24 of the 37 breeds](outputs/breeds.png)

## Results

All three models: 224×224 photos with the same random crops, flips and colour changes, AdamW with a cosine learning rate, label smoothing 0.1, bfloat16 on an RTX 4060 laptop GPU. Code: [src/train.py](src/train.py), notebook: [notebooks/01_transfer_learning.ipynb](notebooks/01_transfer_learning.ipynb).

| Model | Parameters | Epochs | Training | Validation | **Test** | GPU photos/s | CPU ms/photo |
|---|---|---|---|---|---|---|---|
| Small CNN from scratch (lab 02) | 1.2 M | 60 | 15.6 min | 53.7% | **41.2%** | 709 | 45 |
| ResNet-50, head only | 23.6 M | 5 | 0.4 min | 95.4% | – | | |
| ResNet-50, then fine-tuned | 23.6 M | 5 + 10 | 2.3 min | 95.9% | **93.7%** | 1,008 | 42 |
| DINOv2 ViT-S/14, frozen + new head | 21.6 M | 10 | 0.7 min | 96.2% | **94.3%** | 1,024 | 43 |

![Validation accuracy during training](outputs/accuracy_curves.png)

What this shows:

- **Pretrained beats from scratch by far.** The pretrained models pass 90% within two epochs: they already know fur, ears and eyes, and only learn which mix of these means "beagle". With 3,311 photos, the small CNN can't learn all that from nothing.
- **The head alone does most of the work.** ResNet-50 with only its new head reaches 95.4%. Fine-tuning everything adds 0.5 points, because ImageNet already has many dog and cat breeds. For photos far from ImageNet (X-rays, factory parts) fine-tuning matters much more.
- **DINOv2 frozen is the best and the cheapest to train.** Its features, learned without labels, are so general that one linear layer is enough.
- **Speed is about the same** for ResNet-50 and DINOv2: same size, about 1,000 photos per second on the GPU and 42 ms per photo on the CPU ([src/benchmark.py](src/benchmark.py)). The small CNN is *slower* although it is 20 times smaller: it runs 64 filters on the full 224×224 picture, while the other two shrink the picture first.
- The small CNN scores 54% on validation but 41% on test. The validation set is small and comes from the same part of the dataset as the training photos. The pretrained models drop only about 2 points, so they are more robust.

## Where the best model goes wrong

The hardest breeds are the American pit bull terrier (66%) and the Staffordshire bull terrier (70%), close relatives that are mostly confused with each other. Next come ragdoll and birman, two long-haired cats with dark faces and tails.

![The 8 most confident mistakes](outputs/mistakes.png)

Five of the 8 mistakes the model was most sure about are **white boxers** called American bulldogs. Most boxer photos show the usual brown boxer, so a white one looks more like a bulldog. More photos of white boxers would fix it. The keeshond is a black-and-white photo, so the colour that tells it apart from a Pomeranian is missing.

## The demo

[app.py](app.py) wraps the DINOv2 model in a [Gradio](https://www.gradio.app/) page: upload a photo (or click an example), press Submit, and see the 5 most likely breeds with their chances. It runs on this computer only. The screenshot at the top was taken by [screenshot_demo.py](screenshot_demo.py), which drives a headless Chrome. In the screenshot, the Bengal cat gets 92% and the second guess, at 5%, is the Egyptian Mau: the same pair the model confuses most among the cats.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and, for training in minutes, an NVIDIA GPU.

```bash
uv sync                               # install the exact package versions
uv run pytest                         # 8 quick tests on the CPU, no download
uv run python get_data.py             # download the photos into data/ (790 MB, not in git)
uv run python src/train.py dinov2     # also: resnet50, scratch; weights go to models/ (not in git)
uv run python src/benchmark.py        # the speed table
uv run python app.py                  # the demo, at http://127.0.0.1:7860
```

## Data

[Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) by O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar (2012), licence CC BY-SA 4.0. `get_data.py` downloads the copy [kept by timm on Hugging Face](https://huggingface.co/datasets/timm/oxford-iiit-pet): the same photos and the same official split, packed as Parquet files. The original server was not answering when I made this lab.

## Tools

Python, PyTorch, torchvision, timm, DINOv2, Gradio, Playwright, pandas, matplotlib, pytest, ruff and uv.
