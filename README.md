# Numeralith: house number recognition with a CNN

Reads single digits cut from street photos of house numbers. A small network trained from scratch gets **94.8%** of 26,032 test photos right.

![How often each digit is read as each other digit](confusion-cnn.png)

## What it found

- The network is small, at 0.29 million parameters. Its macro F1 score is 0.943.
- The digits 8 and 3 are the hardest, at 91% and 92%. An 8 is most often mistaken for a 6.
- The first version of this project got only about 65% from MobileNetV2. It gave the model pixel values from 0 to 1, but the model was built for values from -1 to 1. No error appeared, only poor results. With the right values it reached 88.9% on the validation photos after 3 of 10 fine-tuning rounds. I stopped it there, so it has no test result.

## How it works

- The photos come from the [Street View House Numbers](https://huggingface.co/datasets/ufldl-stanford/svhn) dataset, and are 32 by 32 pixels in colour.
- 16,000 photos are used for training, 4,000 to decide when to stop, and the full test set only once at the end.
- Training photos are slightly turned, zoomed and shifted. They are never mirrored, because a mirrored digit is a different shape.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python train.py --model cnn
```

Use `--model mobilenet` for the pretrained model. The data downloads the first time. A graphics card helps but isn't needed.

## Test it

```bash
python -m unittest
```

The tests need no download and no training.

## Limits

- The network was trained once, so differences of a point or so could be chance.
- Only 20,000 of the 73,257 training photos are used, to keep training short.
- It reads one digit at a time and doesn't find numbers in a full photo.
