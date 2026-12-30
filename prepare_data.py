"""Download and verify the official CIFAR-10 dataset for the project."""
from pathlib import Path
from torchvision.datasets import CIFAR10


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train = CIFAR10(root=data_dir, train=True, download=True)
    test = CIFAR10(root=data_dir, train=False, download=True)
    print(f"CIFAR-10 ready: {len(train):,} training and {len(test):,} test images.")


if __name__ == "__main__":
    main()
