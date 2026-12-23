# CNN on CIFAR-10, trained from scratch

A small convolutional neural network written and trained from scratch in PyTorch, then opened up: what augmentation changes, which classes it confuses and why, what its first filters learned, and where it looks when it decides (Grad-CAM, written by hand).

**Result:** **91.9% test accuracy** (average of 3 runs) with 1.15 million parameters and 30 epochs, about 2 minutes per run on a laptop GPU (RTX 4060). Data augmentation adds **3.0 percentage points** (88.9% → 91.9%), more than 20 times the spread between runs.

![Grad-CAM: where the model looks](outputs/gradcam.png)

## The basics

A **convolutional neural network (CNN)** is the classic deep learning model for images. Its main tool is the **convolution**: a small grid of numbers (a **filter**) slides over the photo, and at each position it multiplies the filter with the pixels under it and adds them up. The result is bright where the photo looks like the filter. In lab CV1 I wrote edge filters by hand; a CNN **learns** its filters from the data.

![The network](images/cnn_architecture.png)

| Word | Meaning |
|---|---|
| **channel** | one feature map. A photo has 3 (red, green, blue); after the first layer there are 64, one per filter |
| **batch norm** | rescales each channel to mean 0 and spread 1 during training; makes training fast and stable |
| **ReLU** | sets negative numbers to 0. Without it, many layers would be no better than one |
| **max pooling** | keeps the largest value of each 2×2 square: the picture gets 2 times smaller, and small shifts matter less |
| **epoch** | one pass through all 45,000 training photos |
| **augmentation** | a slightly different copy of each photo every epoch (moved a few pixels, mirrored), with the same label |
| **overfitting** | the model memorises the training photos instead of learning what makes a cat a cat |
| **Grad-CAM** | a heatmap of the parts of the photo that pushed the predicted class up |

## The data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 colour photos of 32×32 pixels in 10 classes. I use 45,000 for training, 5,000 for validation (to watch the training), and the 10,000 test photos only once, at the end.

![The 10 classes, and one photo augmented 10 times](outputs/data_and_augmentation.png)

## 1. The model and the training

[src/model.py](src/model.py): three stages of two blocks (convolution → batch norm → ReLU), each followed by max pooling, then the average of each channel and one linear layer. [src/train.py](src/train.py) trains it with SGD and a one-cycle learning rate (it rises for the first 20% of the steps, then falls to almost 0), in bfloat16 on the GPU.

## 2. The effect of augmentation

Same model, epochs, learning rate and seeds; the only difference is augmentation (random crop with 4 pixels of padding, and left-right flip). Each setting was trained 3 times.

| | Seed 0 | Seed 1 | Seed 2 | **Mean** | Final training accuracy |
|---|---|---|---|---|---|
| Without augmentation | 88.91% | 88.76% | 89.10% | **88.92%** | 100.0% |
| With augmentation | 91.78% | 92.07% | 91.93% | **91.93%** | 97.4% |

![Training curves](outputs/training_curves.png)

Without augmentation the model reaches 100% on its training photos but 89% on new ones: it has memorised them. With augmentation it never sees the same photo twice, so it can't memorise, and it does better on photos it has never seen.

## 3. Confusion matrix and mistakes

![Confusion matrix](outputs/confusion_matrix.png)

The worst mix-ups are cat ↔ dog (82 and 76 photos), truck → car (32), and bird → airplane (29). These classes look alike at 32×32 pixels. Animals are almost never taken for vehicles. Cats (83%) and dogs (87%) are the hardest classes, cars (96%) the easiest.

The 10 mistakes the model was most sure about, one per true class:

![10 mistakes](outputs/mistakes.png)

| Photo | True → predicted | My guess |
|---|---|---|
| #2405 | cat → frog | **The label is wrong**: it's a frog. CIFAR-10 has a few labelling errors; the model is right here |
| #5548 | ship → airplane | a thin dark shape standing up against a grey sky, like a plane's tail |
| #4784 | airplane → ship | a seaplane on water: the water says "ship" |
| #9840 | deer → horse | a black silhouette, no antlers visible |
| #7311 | automobile → truck | a high, boxy pickup-like car, on the border between the classes |
| #3450 | truck → automobile | seen from the front, the size that tells a truck from a car is lost |
| #9635 | horse → deer | a rider hides most of the horse |
| #8545 | frog → cat | a grey, furry-looking shape; hard even for a person |
| #9132 | bird → frog | a round, crouching bird on sandy ground, like many frog photos |
| #3524 | dog → deer | a slim brown animal with long legs, standing on grass |

The background often decides (water → ship, grass → deer), or the object is small or hidden.

## 4. Inside the model

**First-layer filters.** The 64 learned 5×5 colour filters. Most detect a colour or a colour contrast (blue next to orange); a few detect spots and edges, like the hand-written filters of lab CV1.

![First-layer filters](outputs/first_layer_filters.png)

**Grad-CAM** ([src/gradcam.py](src/gradcam.py), written with PyTorch hooks, not a library). Each of the 256 feature maps of the last convolution layer gets a weight: how much the class score depends on it (the average of its gradient). The weighted sum, positive part only, is the heatmap. In the picture at the top, the four correct answers look at the object itself. The last photo is a mistake: a horse with a rider taken for a deer. The heat is on the horse's brown back, not on the rider, and a patch of brown fur outdoors looks like a deer to this model.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and, for training in minutes, an NVIDIA GPU (on the CPU it works but is slow).

```bash
uv sync                                           # install the exact package versions
uv run pytest                                     # 6 quick tests on the CPU, no download
uv run python src/train.py --augment --seed 0     # downloads CIFAR-10 (170 MB) into data/, trains, saves models/aug_seed0.pt
uv run python src/train.py --no-augment --seed 0  # the same without augmentation
```

The [notebook](notebooks/01_cnn_cifar10.ipynb) needs the six runs (seeds 0, 1 and 2, with and without augmentation). The data and the trained weights are not in git; the numbers of every run are in [outputs/runs/](outputs/runs).

## Tools

Python, PyTorch, torchvision, scikit-learn, matplotlib, pytest, ruff and uv.
