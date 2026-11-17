"""Lesson 1: what goes INTO the model and what comes OUT.

Run from the sem-rad folder:
    .venv/bin/python learn/01_inputs_outputs.py

Uses the real CIFAR-10 data in .cache/cifar10 and the real model from training/model.py.
The model here is UNTRAINED (random weights), so its guesses are random. That's the point:
in lesson 2 we'll see how training changes that.
"""

import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, "training")  # so we can import our own files
import data  # noqa: E402  (training/data.py)
from model import SmallCNN  # noqa: E402  (training/model.py)

OUT = Path("learn/out")
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)


def heading(text):
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


# ---------------------------------------------------------------- 1. the raw data
heading("1. THE RAW DATA: a picture and its label")
raw = data._CIFAR10(".cache/cifar10", train=True, transform=None)  # no preprocessing yet
print(f"training images in the file: {len(raw)}")
print(f"the 10 classes: {raw.classes}")

img, label = raw[0]  # one example = (picture, number of the correct class)
print(f"\nexample 0: a {img.size[0]}x{img.size[1]} pixel picture, label = {label} -> '{raw.classes[label]}'")

# Save 16 examples as one big picture you can open in VS Code.
scale, n = 4, 16
grid = Image.new("RGB", (n // 2 * 32 * scale, 2 * (32 * scale + 16)), "white")
draw = ImageDraw.Draw(grid)
for i in range(n):
    im, lab = raw[i]
    x, y = (i % 8) * 32 * scale, (i // 8) * (32 * scale + 16)
    grid.paste(im.resize((32 * scale, 32 * scale), Image.NEAREST), (x, y))
    draw.text((x + 2, y + 32 * scale + 2), f"{i}: {raw.classes[lab]}", fill="black")
grid.save(OUT / "samples.png")
print(f"saved 16 example pictures with their labels to {OUT / 'samples.png'}  <- open it!")

# ---------------------------------------------------------------- 2. picture -> numbers
heading("2. A PICTURE IS JUST NUMBERS")
# The model can't see pictures, only numbers (tensors = multi-dimensional arrays).
# Each pixel has 3 colour values: Red, Green, Blue, each 0..255.
r, g, b = img.getpixel((0, 0))
print(f"top-left pixel of example 0: R={r} G={g} B={b}  (0 = dark, 255 = bright)")

_, val_ds, _ = data.build_datasets("cifar10", Path(".cache/cifar10"), augment=False)
x, y = val_ds[0]  # same kind of example, but now preprocessed exactly like in training
print(f"\nafter preprocessing the picture is a tensor of shape {tuple(x.shape)}")
print("   = 3 colour channels x 32 rows x 32 columns = 3072 numbers")
print(f"   values are 'normalized': roughly centered on 0 (min {x.min():.2f}, max {x.max():.2f}, mean {x.mean():.2f})")
print(f"   red channel, first row, first 6 pixels: {[round(v, 2) for v in x[0, 0, :6].tolist()]}")
print(f"the label stays just a number: {y} ('{raw.classes[y]}')")

# ---------------------------------------------------------------- 3. batches
heading("3. A BATCH: the model looks at several pictures at once")
batch_x = torch.stack([val_ds[i][0] for i in range(4)])
batch_y = torch.tensor([val_ds[i][1] for i in range(4)])
print(f"4 pictures stacked: shape {tuple(batch_x.shape)}  (batch, channels, height, width)")
print(f"their 4 labels:     {batch_y.tolist()} = {[raw.classes[i] for i in batch_y]}")

# ---------------------------------------------------------------- 4. through the model
heading("4. THROUGH THE MODEL, LAYER BY LAYER")
model = SmallCNN(in_channels=3)  # fresh model = random weights, knows nothing yet
model.eval()
print(f"the model has {sum(p.numel() for p in model.parameters()):,} adjustable numbers (weights)")
print(f"\ninput                          {tuple(batch_x.shape)}")
h = batch_x
for i, block in enumerate(model.features):
    h = block(h)
    print(f"after block {i + 1} (conv,conv,pool)  {tuple(h.shape)}   <- more channels, smaller picture")
h = model.head[0](h)
print(f"after average pooling          {tuple(h.shape)}")
h = model.head[1](h)
print(f"after flatten                  {tuple(h.shape)}       <- 128 numbers that describe each picture")
out = model(batch_x)
print(f"after the final linear layer   {tuple(out.shape)}        <- 10 numbers per picture: one per class")

# ---------------------------------------------------------------- 5. the output
heading("5. THE OUTPUT: 10 scores -> probabilities -> a guess")
scores = out[0]
probs = torch.softmax(scores, dim=0)  # turns any 10 numbers into probabilities that sum to 1
print(f"picture 0 is really a '{raw.classes[batch_y[0]]}'. The model's output for it:\n")
print(f"{'class':12s} {'score':>8s} {'probability':>12s}")
for c in range(10):
    print(f"{raw.classes[c]:12s} {scores[c]:8.3f} {probs[c]:11.1%}")
guess = int(scores.argmax())
print(f"\nguess = the class with the highest score = '{raw.classes[guess]}'")
print("All probabilities are close to 10%: the untrained model has no idea. That's 1-in-10 guessing.")

with torch.no_grad():
    sample = torch.stack([val_ds[i][0] for i in range(1000)])
    truth = torch.tensor([val_ds[i][1] for i in range(1000)])
    acc = (model(sample).argmax(1) == truth).float().mean()
print(f"accuracy of the untrained model on 1000 pictures: {acc:.1%}  (our trained one reached ~85%)")
