# Brain Tumor Classifier

A deep learning image classifier that looks at thousands of brain MRI scans and predicts whether the scan shows a glioma, meningioma, pituitary tumor, or no tumor at all. It makes mistakes at first but learns from them — the more images it sees with the correct label, the better it gets at identifying patterns.

---
## Demo

![Demo](demo.gif)

## Learning Context

This project was built as part of my self-directed full stack learning journey.

Credits to **NeuralNine** on YouTube for the excellent tutorial.

Original tutorial: [Brain Tumor Classification - NeuralNine](https://www.youtube.com/watch?v=mGJ6OZmR-Xk)

Dataset: [Brain Tumor MRI Dataset - Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

---

## What It Does

- Classifies brain MRI scans into 4 categories: **glioma**, **meningioma**, **pituitary tumor**, or **no tumor**
- Trained on 5,600 MRI images, tested on 1,600 unseen images
- Displays a random test image with the model's prediction vs the ground truth label
- Built and iterated through three approaches to improve accuracy

---

## Accuracy Results — Three Approaches

| Approach | Test Accuracy | What Changed |
|----------|--------------|--------------|
| Baseline CNN | 90.50% | Original model trained from scratch |
| Data Augmentation | 90.69% | Added random flips, rotations, brightness changes to training images |
| Transfer Learning | 95.13% | Used pretrained ResNet18, unfroze last block for fine-tuning |

The most interesting finding was that transfer learning is significantly faster to train and produces better results — because the model already knows how to detect shapes, edges and patterns from being trained on 1.2 million images. You're just teaching it the brain tumor specific patterns on top of that existing knowledge.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| PyTorch | Building and training the neural network |
| torchvision | Image transforms, DataLoader, pretrained ResNet18 |
| matplotlib | Visualising MRI scans and predictions |
| JupyterLab | Interactive development environment |

---

## How a CNN Works

A CNN (Convolutional Neural Network) is a deep learning algorithm designed to analyse images. It works by detecting increasingly complex patterns layer by layer:

- **First layers** detect simple patterns — edges, lines, curves
- **Middle layers** combine those into shapes and textures
- **Final layers** combine everything to make a classification decision

Each layer passes its findings to the next, building up from simple pixel patterns to complex tumor characteristics. The network makes a prediction, measures how wrong it was against the known label, and adjusts its weights slightly. Repeat this thousands of times and it gets very good at recognising patterns it has never explicitly been told to look for.

---

## What is Transfer Learning?

Instead of training a neural network from scratch on your specific dataset, transfer learning starts with a model already trained on millions of images. It already understands shapes, textures and complex visual patterns. You freeze that existing knowledge and just train a new final layer on your specific task.

The result is faster training, better accuracy, and the ability to work well even with smaller datasets.

---

## Running Locally

**1. Clone the repository**
```bash
git clone https://github.com/verweyruan/brain_tumor_ml.git
cd brain_tumor_classifier
```

**2. Create virtual environment**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**
```bash
pip install torch torchvision matplotlib jupyterlab
```

**4. Download the dataset**

Download from [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and place it in a `data/` folder:
```
data/
    Training/
        glioma/
        meningioma/
        notumor/
        pituitary/
    Testing/
        glioma/
        meningioma/
        notumor/
        pituitary/
```

**5. Open JupyterLab**
```bash
jupyter lab
```

Open the notebook and run cells in order.

---

## Key Concepts I Learned

- How a CNN detects patterns in images through convolutional layers
- How the training loop works — forward pass, loss calculation, backpropagation, weight updates
- Why data augmentation helps — showing the model images in different orientations and brightness levels makes it more robust
- How transfer learning works and why it outperforms training from scratch
- How to use MPS (Apple Silicon GPU) with PyTorch for faster training on M3 Mac
- Why test data should never be augmented — you need clean unmodified images to measure real performance

---

## Notes

- Dataset is not included in this repo due to size — download from Kaggle link above
- Trained model weights (`.pth` files) are not included — run the notebook to train your own
- MPS device is used automatically on Apple Silicon Macs for GPU acceleration

---

## License

MIT License — free to use and modify for personal use.