import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

transform_cifar10_standard = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

transform_cifar10_flipcrop = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

cifar10_train_std = datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform_cifar10_standard
)

cifar10_train_flipcrop = datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform_cifar10_flipcrop
)

cifar10_test = datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform_cifar10_standard
)

cifar10_tr_std_loader = DataLoader(cifar10_train_std, batch_size=64, shuffle=True)
cifar10_tr_flipcrop_loader = DataLoader(cifar10_train_flipcrop, batch_size=64, shuffle=True)
cifar10_test_loader = DataLoader(cifar10_test, batch_size=64, shuffle=True)
