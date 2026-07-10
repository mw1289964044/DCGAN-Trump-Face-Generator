# DCGAN Trump Face Generator

This repository contains a Deep Convolutional Generative Adversarial Network (DCGAN) implementation for generating synthetic face images in the style of Donald Trump.

## Project Overview

The project demonstrates the core DCGAN architecture with:
- A discriminator to classify real vs. generated images
- A generator to synthesize new images from random noise
- Training loop using adversarial loss

## Repository Layout

- `as2.py`: main DCGAN training and inference script
- `generator.pth`: pre-trained generator model checkpoint
- `trump/`: input dataset directory (images for training)
- `DonaldTrump600/`: alternative dataset with 600 images
- `generated_images/`: output directory for generated samples (created during training)

## Requirements

Python 3.7+ with the following packages:

- `torch`
- `torchvision`
- `matplotlib`

Install them with:

```bash
pip install -r requirements.txt
```

## Usage

### Training

To train the DCGAN from scratch:

```bash
python as2.py
```

The script will:
1. Load images from the `trump/` directory
2. Train the discriminator and generator for the specified epochs
3. Save generated samples to `generated_images/` during training

### Using a pre-trained model

The `generator.pth` file contains a pre-trained generator. To load and use it:

```python
import torch
from as2 import Generator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generator = Generator().to(device)
generator.load_state_dict(torch.load('generator.pth', map_location=device))

z = torch.randn(1, 100, 1, 1).to(device)
with torch.no_grad():
    generated_image = generator(z)
```

## Configuration

Key hyperparameters in `as2.py`:

- `z_dim`: latent vector dimension (default: 100)
- `batch_size`: training batch size (default: 1024)
- `lr`: learning rate (default: 0.0002)
- `epochs`: number of training epochs (default: 10000)

Adjust these in the script to modify training behavior.

## Data

The project uses a directory structure with face images:

```
trump/
├── 0/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
```

Replace with your own image dataset as needed.

## Notes

- Training requires a GPU for reasonable performance (CUDA device).
- Generated output samples are saved to `generated_images/` but are not tracked by default.
- Model checkpoints (`*.pth` files) are also ignored by default; save them separately if needed for release.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
