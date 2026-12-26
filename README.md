# Generative Models: GANs and VAEs

## M608 Business Project in Computer Science

A comprehensive exploration of Generative Adversarial Networks (GANs) and Variational Autoencoders (VAEs) across multiple datasets and architectures, including a mobile application for model deployment.

## Project Overview

This project implements and compares various generative models across different datasets, focusing on:

- **Deep Convolutional GANs (DCGANs)** for image generation
- **Conditional GANs (CGANs)** for controlled generation
- **Variational Autoencoders (VAEs)** for latent space representation
- **Cross-platform deployment** through an iOS application

## UniGen: one model for all four datasets

![Random UniGen samples: doodles, photos, digits and clothing](screenshots/unigen_samples.png)

*Random samples made on a MacBook, not hand-picked.*

UniGen is a flow-matching model, not a GAN or a VAE. It starts from random noise and turns it into a 32×32 image in 20 steps. You choose a **style** (QuickDraw, CIFAR-10, MNIST or Fashion-MNIST) and a **class**, and you can mix two classes, such as a cat and a bird.

It has 25 million parameters and uses only layers that an FPGA's neural network accelerator (DPU) can run. The same weights run on:

| Device | How | Speed |
|---|---|---|
| iPhone | The app in [GANs/](GANs/) | About 0.08 s per image (37 images in about 3 s, timed by hand) |
| Mac (M3 Pro) | The same app, or [Python with MLX](unified/mlx_port/) | About 0.05 s per image in batches |
| AMD KRIA KR260 | 8-bit integers on the DPU, with a [web demo](unified/kr260/demo/) | About 0.3 s per colour image |

FID scores (lower is better), from 10,000 images per style:

| | CIFAR-10 | QuickDraw | MNIST | Fashion-MNIST |
|---|---|---|---|---|
| UniGen | 12.3 | 1.7 | 1.4 | 4.4 |
| Real held-out images | 3.2 | 0.9 | 1.2 | 1.5 |

These are for the full-precision model, with the guidance strength tuned on the same test images, so they are slightly optimistic. Cars and horses usually look good; cats and dogs are the weakest. Combinations missing from the training data, such as a photo of a mug, mostly don't work.

- **Try it:** open the Xcode project (see [Setup](#setup)) and choose "UniGen: All Styles". The weights are included.
- **Read more:** the [plan](unified/PLAN.md), the [results](unified/PHASE3_RESULTS.md) and [what the DPU supports](unified/kr260/SUPPORTED_OPS.md).
- **Train it:** [unified/train.py](unified/train.py). The deployed model took 8 hours on one RTX PRO 6000.

## Project Structure

### Datasets & Implementations

#### CIFAR-10

- **DCGAN** ([cifar_10/dcgan/main.py](cifar_10/dcgan/main.py))
  - Deep convolutional architecture for 32×32 color images
  - Multiple training runs with hyperparameter tuning
- **VAE** ([cifar_10/vae/](cifar_10/vae/))
  - Standard VAE implementation
  - SiLU activation variant for improved stability

#### MNIST

- **Digits DCGAN** ([mnist/digits/dcgan.py](mnist/digits/dcgan.py))
  - Classic handwritten digit generation
- **Fashion MNIST** ([mnist/fashion/](mnist/fashion/))
  - Conditional GAN for fashion items
  - VAE implementation for clothing generation

#### Quick Draw

- **VAE** ([quick_draw/vae/](quick_draw/vae/))
  - Sketch-based generative modeling

### Mobile Application

- **iOS App** ([GANs/](GANs/))
  - Swift-based mobile application
  - Real-time model inference on device
  - Integration of trained generator models

### Analysis & Experiments

- [analysis.ipynb](analysis.ipynb) - Model evaluation
- [DCGAN_MNIST.ipynb](DCGAN_MNIST.ipynb) - DCGAN experiments
- [ipynb/vae.ipynb](ipynb/vae.ipynb) - VAE analysis

### Model Artifacts

- [models_weights/](models_weights/) - Saved model checkpoints from training runs
  - SafeTensors format for efficient serialization
  - Multiple snapshots across training epochs
  - Generated image samples for evaluation

## Setup

### Python Environment

```bash
uv sync
```

### iOS Application

Open [GANs/GANs.xcodeproj](GANs/GANs.xcodeproj) in Xcode to build and run the mobile app.

## Key Features

### Implemented Architectures

- **DCGAN**: Stable training with convolutional architectures
- **Conditional GAN**: Label-conditioned generation for controlled outputs
- **VAE**: Latent space learning with reconstruction and KL divergence losses

### Training Optimizations

- Multiple output directories tracking training experiments
- Hyperparameter tuning across learning rates, batch sizes, and architectures
- Model checkpointing at regular intervals
- Loss tracking and visualization

### Mobile Deployment

- Swift-MLX integration for on-device inference
- Optimized model weights for mobile performance
- Real-time generation capabilities

## Project Goals

1. **Comparative Analysis**: Evaluate GANs vs VAEs for different generation tasks
2. **Architecture Exploration**: Test various network designs and activation functions
3. **Practical Deployment**: Deploy models in production-ready mobile application
4. **Dataset Diversity**: Train across multiple datasets to understand model generalization

## Training Results

Model weights and generated samples are preserved in the [models_weights/](models_weights/) directory, organized by timestamp. Each training run includes:

- Generator and discriminator/encoder-decoder weights
- Generated image samples

## Future Work

- Extend to additional datasets (CelebA, ImageNet subsets)
- Implement StyleGAN architectures
- Enhance mobile app
- Compare computational efficiency across architectures

## YouTube Link

[![Watch the video](https://img.youtube.com/vi/-rIP5dT_nKY/maxresdefault.jpg)](https://youtu.be/-rIP5dT_nKY)

### [Watch this video on YouTube](https://youtu.be/-rIP5dT_nKY)

## License

The code is released under the [MIT License](LICENSE). The datasets are not included and have their own terms.

---

**Course**: M608 Business Project in Computer Science  
**Focus**: Image Generative Models, Mobile Deployment
