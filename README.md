# CIFAR-10 Image Classification & Adversarial Robustness

**Omar Siam | MSc Computational Data Science, Khalifa University**

A controlled PyTorch study of the trade-off between clean image classification performance and robustness to white-box adversarial perturbations. The project compares three CNN architectures and optimizes a hybrid adversarial training strategy using five experimental configurations (H1–H5).

[Main research notebook](notebooks/02_cifar10_exploration.ipynb) · [Research report (PDF)](report/research-report.pdf) · [Experimental results](results/)

## Research question

Can a CNN retain useful clean-image accuracy while becoming less vulnerable to adversarial perturbations? The hybrid approach combines clean, augmented, FGSM-attacked, and PGD-attacked views of the same training image. Five configurations investigate loss weighting, learning rate, and weight decay; the selected H5 model uses equal loss weights and a learning rate of 0.001.

- **Dataset:** CIFAR-10, 60,000 RGB images across 10 classes; 45,000 train, 5,000 validation, and 10,000 official test samples.
- **Models:** Simple CNN, Improved CNN, CIFAR-10-adapted ResNet-18, and five hybrid Improved CNN configurations.
- **Evaluation:** clean accuracy, FGSM and PGD-40 robust accuracy (untargeted, white-box, L∞ ε = 8/255; PGD step size = 2/255, 40 steps, three restarts at final evaluation).
- **Selection:** equally weighted clean and PGD-40 validation accuracy. H5 achieved a validation score of 52.90% versus 52.67% for H3.

## Results

Official CIFAR-10 test set (10,000 images, recorded experimental results):

| Model | Clean accuracy | FGSM robust accuracy | PGD-40 robust accuracy |
|---|---:|---:|---:|
| Baseline CNN | 70.45% | 2.06% | 0.11% |
| Improved CNN | 87.72% | 3.74% | 0.00% |
| ResNet-18 | 91.17% | 7.41% | 0.00% |
| **H5 — Hybrid Improved CNN** | **74.92%** | **40.93%** | **29.68%** |

H5 improved FGSM and PGD-40 robustness by 37.19 and 29.68 percentage points respectively compared with the clean Improved CNN, while reducing clean accuracy by 12.80 points. The result is a trade-off, not a universal improvement. Robust accuracy here counts examples correctly classified both before and after the attack, divided by the entire evaluated set.

![Hybrid validation accuracy versus PGD-40 robustness](notebooks/hybrid_validation_tradeoff.png)

The result is specific to the evaluated attacks, perturbation budget and fixed experimental seed. H5 was the best observed candidate under the specified balanced selection criterion; this does not establish statistically significant superiority or general robustness to unseen attacks.

## Interactive adversarial explorer

Section 10 of the [main notebook](notebooks/02_cifar10_exploration.ipynb) visualizes the original image, adversarial perturbation, attacked image, predictions, and confidence scores.

![PGD-40 adversarial example](notebooks/pgd40_adversarial_example.png)

## Repository structure

```text
notebooks/               Main notebook and initial experiments
results/                 Saved metrics, plots, predictions and split indices
runs/                    Recorded environment and seeded split
report/                  Research report PDF
presentation_restore.py  Restore saved models for the interactive explorer
prepare_data.py          Download the CIFAR-10 data locally
requirements.txt         Python dependencies
```

## Getting started

Python 3.11 was used for the original experiments. The code selects CUDA, Apple MPS, or CPU automatically. Install the dependencies in an isolated environment and run the following commands from the repository root:

```bash
python -m venv .venv
# Activate the environment in your shell, then:
python -m pip install -r requirements.txt
python prepare_data.py
jupyter lab
```

For exploratory analysis and training, open `notebooks/02_cifar10_exploration.ipynb` and start at Section 1. Run cells in their documented order. Skip the optional restoration cell at the very top when retraining. Training and adversarial testing can be computationally expensive; later sections may require outputs from earlier sections. The recorded software versions and experimental seeds (split = 4480; training = 606) are preserved in [the environment record](runs/controlled_study_environment.json). Exact reproduction across hardware or versions is not guaranteed.

For the saved-model demonstration, obtain the eight model checkpoints from the original project archive or the optional demo checkpoint package (when published), extract them into `models/`, and run the top restoration cell followed by Section 10.1 and 10.2. The dataset must already be downloaded. The main repository intentionally excludes raw datasets, model checkpoints and training-resume state.

The `Initial Trials.ipynb` notebook records earlier experiments for context, rather than the final evaluation protocol. The final metrics above come from [final_model_comparison.csv](results/final_model_comparison.csv). The [model selection record](results/final_model_selection.json) stores H5's training parameters and checkpoint checksum.

## Research report

The full report describes the methodology, architecture selection, adversarial evaluation, ablation experiments, findings, and limitations. [Read the PDF](report/research-report.pdf).

This is a university research project, not a peer-reviewed publication. The repository preserves the original research implementation and recorded results; the public report removes the student identification number.
