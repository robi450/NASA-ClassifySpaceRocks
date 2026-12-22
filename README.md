# Classifying space rocks with PyTorch

**My first machine learning project · Microsoft Build Data Science Workshop · May 2021**

[Explore the original Jupyter notebook](ClassifySpaceRockProgram.ipynb)

I worked through this guided NASA-themed image classification project to learn how a model trained on everyday images can be adapted to distinguish two classes of rock photographs.

## How the classifier works

1. Load labeled images from [Data](Data) and display a random sample to inspect the training material.
2. Prepare image crops and split the dataset into training and evaluation subsets.
3. Load a pretrained ResNet-50 and freeze its existing parameters.
4. Replace the final layer with a two-class classifier and train it using Adam. The notebook selects a GPU when available and otherwise uses the CPU.

## Reading the results

The original notebook preserves my workshop session. Two saved cells report undefined names (`transforms` and `trainloader`). Another cell displays about 74.4% accuracy. I would rerun the complete notebook in a clean environment before treating that number as a benchmark.

## What I would test next

Some photographs include rulers and labels. I’d compare predictions on the same images with and without those background details to check what the model learned. I’d also fix the data split, use deterministic evaluation crops and report per-class errors.

*Roberto C. Torres · Python, PyTorch, torchvision, NumPy, Pillow and Matplotlib*
