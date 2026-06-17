import torch.nn as nn

class LogisticRegressionNN(nn.Module):
    """
    Neural Network which classifies CIFAR10 by simple logistic regression.

    Attrs:
        inputs -> linear -> outputs
    """
    def __init__(self):
        """
        Initialize the network by defining all layers.
        """
        super().__init__()
        self.linear = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        """
        Forward pass of the network.
        :param x: (Tensor) input tensor.
        :return: (Tensor) output tensor.
        """
        x = x.view(x.size(0), -1)
        x = self.linear(x)

        return x


class SimpleNN(nn.Module):
    """
    Neural Network which classifies CIFAR10 only using fully connected and activation layers.

    Attrs:
        inputs -> fc1 -> relu -> fc2 -> relu -> fc3 -> outputs
    """
    def __init__(self, out1, out2):
        """
        Initialize the network by defining all layers.
        :param out1: (int) number of output features for first fc layer.
        :param out2: (int) number of output features for second fc layer.
        """
        super().__init__()

        self.fc1 = nn.Linear(3 * 32 * 32, out1)
        self.fc2 = nn.Linear(out1, out2)
        self.fc3 = nn.Linear(out2, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Forward pass of the network.
        :param x: (Tensor) input tensor.
        :return: (Tensor) output tensor.
        """
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        return x


class Conv2NN(nn.Module):
    """
    Neural Network which classifies CIFAR10 using 2 convolutional layers.

    Attrs:
        inputs -> conv1 -> relu -> pool -> conv2 -> relu -> pool -> fc1 -> relu -> fc2 -> outputs
    """
    def __init__(self, c1_out, c2_out, fc1_out):
        """
        Initialize the network by defining all layers.
        :param c1_out: (int) number of output features for first conv layer.
        :param c2_out: (int) number of output features for second conv layer.
        :param fc1_out: (int) number of output features for the fc layer.
        """
        super().__init__()

        self.conv1 = nn.Conv2d(3, c1_out, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1_out, c2_out, kernel_size=3, padding=1)

        self.fc1 = nn.Linear(c2_out * 8 * 8, fc1_out)
        self.fc2 = nn.Linear(fc1_out, 10)

        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()


    def forward(self, x):
        """
        Forward pass of the network.
        :param x: (Tensor) input tensor.
        :return: (Tensor) output tensor.
        """
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


class Conv3NN(nn.Module):
    """
    Neural Network which classifies CIFAR10 using 3 convolutional layers.

    Attrs:
        inputs -> conv1 -> relu -> pool -> conv2 -> relu -> pool -> conv3 -> relu -> pool -> fc1 -> relu -> fc2
        -> outputs
    """
    def __init__(self, fc1_out):
        """
        Initialize the network by defining all layers.
        :param fc1_out: (int) number of output features for the fc layer.
        """
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.fc1 = nn.Linear(128 * 4 * 4, fc1_out)
        self.fc2 = nn.Linear(fc1_out, 10)

        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Forward pass of the network.
        :param x: (Tensor) input tensor.
        :return: (Tensor) output tensor.
        """
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


class FinalConvNN(nn.Module):
    """
    Neural Network which classifies CIFAR10 using 3 convolutional layers and batch normalization layers.

    Attrs:
        inputs -> conv1 -> bn1 -> relu -> pool -> conv2 -> bn2 -> relu -> pool -> conv3 -> bn3 -> relu -> pool -> fc1
        -> relu -> fc2 -> outputs
    """
    def __init__(self, fc1_out):
        """
        Initialize the network by defining all layers.
        :param fc1_out: (int) number of output features for the fc layer.
        """
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)

        self.fc1 = nn.Linear(128 * 4 * 4, fc1_out)
        self.fc2 = nn.Linear(fc1_out, 10)

        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Forward pass of the network.
        :param x: (Tensor) input tensor.
        :return: (Tensor) output tensor.
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)

        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x