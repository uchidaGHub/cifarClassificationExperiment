import torch
import matplotlib.pyplot as plt
from torch.utils.data import Subset, DataLoader
import numpy as np

def evaluate_model(model, dataloader, device):
    """
    Evaluate model performance.
    :param model: (nn.Module) model to be evaluated.
    :param dataloader: (DataLoader) dataset to be used for testing.
    :param device: Device to be used to run the training process.
    :return: (float) accuracy score of the classification.
    """
    model.eval()
    num_correct = 0
    num_samples = 0

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            y_probs = model(X)
            y_pred = torch.argmax(y_probs, dim=1)
            num_correct += (y == y_pred).sum().item()
            num_samples += y.size(0)

    return num_correct / num_samples


def _train_single_epoch(model, dataloader, criterion, optimizer, device):
    """
    Train the model on a single epoch.
    :param model: (nn.Module) model to be trained.
    :param dataloader: (DataLoader) dataset to be used for training.
    :param criterion: Loss function to be used to calculate loss.
    :param optimizer: Optimizer algorithm to be used for training.
    :param device: Device to be used to run the training process.
    """
    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        y_pred = model(X)
        loss = criterion(y_pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train_model(
        model, train_loader, test_loader, criterion,
        optimizer, num_epochs, device, checkpoint_path, retrain_p, checkpoint={}
):
    """
    Train the model for given training dataset, and evaluate it against test set after the training is done.
    :param model: (nn.Module) model to be trained.
    :param train_loader: (DataLoader) dataset to be used for training.
    :param test_loader: (DataLoader) dataset to be used for testing.
    :param criterion: Loss function to be used to calculate loss.
    :param optimizer: Optimizer algorithm to be used for training.
    :param num_epochs: (int) number of epochs.
    :param device: Device to be used to run the training process.
    :param checkpoint_path: (str) path to checkpoint folder.
    :param retrain_p: (bool) if True, the model will be retrained from beginning.
        If False, the model training will be resumed from the checkpoint.
    :param checkpoint: (dict(str, Any)) Attributes to save as checkpoint, if there are any other.
        Defaults to empty dictionary.
    :return: Final evaluation accuracy of the model.
    """
    if retrain_p:
        epoch = 0
        loss = 0
    else:
        loaded_checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(loaded_checkpoint["model_state_dict"])
        optimizer.load_state_dict(loaded_checkpoint["optimizer_state_dict"])
        epoch = loaded_checkpoint["epoch"]
        loss = loaded_checkpoint["loss"]

    while epoch < num_epochs:
        model.train()
        print(f"Training epoch {epoch + 1}/{num_epochs} ...")

        _train_single_epoch(model, train_loader, criterion, optimizer, device)
        epoch += 1

        new_checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss
        }

        new_checkpoint.update(checkpoint)
        torch.save(new_checkpoint, checkpoint_path)

    print("Training Complete! Evaluating...")

    accuracy = evaluate_model(model, test_loader, device)

    return accuracy


def train_model_monitor(
        model, train_loader, test_loader, criterion,
        optimizer, num_epochs, device, checkpoint_path, retrain_p
):
    """
    Train the model for given dataset. Returns list of training and test accuracy for each epoch.
    :param model: (nn.Module) model to be trained.
    :param train_loader: (DataLoader) dataset to be used for training.
    :param test_loader: (DataLoader) dataset to be used for testing.
    :param criterion: Loss function to be used to calculate loss.
    :param optimizer: Optimizer algorithm to be used for training.
    :param num_epochs: (int) number of epochs.
    :param device: Device to be used to run the training process.
    :param checkpoint_path: (str) path to checkpoint folder.
    :param retrain_p: (bool) if True, the model will be retrained from beginning.
        If False, the model training will be resumed from the checkpoint.
    :return: (list(float), list(float)) lists of training and test accuracy for each epoch.
    """
    if retrain_p:
        epoch = 0
        loss = 0
        train_acc = evaluate_model(model, train_loader, device)
        test_acc = evaluate_model(model, test_loader, device)
        list_train_acc = [train_acc]
        list_test_acc = [test_acc]
    else:
        checkpoint = torch.load(checkpoint_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch = checkpoint["epoch"]
        loss = checkpoint["loss"]
        list_train_acc = checkpoint["list_train_acc"]
        list_test_acc = checkpoint["list_test_acc"]

    while epoch < num_epochs:
        model.train()
        print(f"Training epoch {epoch + 1}/{num_epochs} ...")

        _train_single_epoch(model, train_loader, criterion, optimizer, device)

        train_acc = evaluate_model(model, train_loader, device)
        test_acc = evaluate_model(model, test_loader, device)

        list_train_acc.append(train_acc)
        list_test_acc.append(test_acc)
        epoch += 1

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "list_train_acc": list_train_acc,
            "list_test_acc": list_test_acc
        }

        torch.save(checkpoint, checkpoint_path)

    print("Training Complete!")

    return list_train_acc, list_test_acc


def plot_learning_curve(list_train_acc, list_test_acc, file_name):
    """
    Draw learning curve of training and testing accuracy.
    :param list_train_acc: (list(float)) list of training accuracy.
    :param list_test_acc: (list(float)) list of testing accuracy. Must have same length as list_train_acc.
    :param file_name: (str) name of the file to save the plot figure.
    """
    x_line = range(len(list_train_acc))

    plt.plot(x_line, list_train_acc, color="blue", label="Training accuracy")
    plt.plot(x_line, list_test_acc, color="orange", label="Test accuracy")

    plt.title("Learning Curve")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy Score")
    plt.legend()
    plt.ylim(0, 1)

    plt.savefig(file_name)
    plt.show()


def cross_validation(
        model_class, list_param_dict, dataloader, criterion, optimizer_class, lr, epochs_per_param,
        device, checkpoint_path, retrain_p
):
    """
    Perform cross validation with given model class to find the best hyperparameters which perform well on CIFAR10
    classification.
    :param model_class: Model class to run CV on.
    :param list_param_dict: (list(dict(str, float))): List of hyperparameter combinations to check.
        Each combination is organized as dictionary, where key is name of the variable, and value is its value.
    :param dataloader: Datasets used for cross validation.
    :param criterion: Loss function to be used to calculate loss.
    :param optimizer_class: Optimizer algorithm to be used for training.
    :param lr: (float) Learning-rate for the optimizer.
    :param epochs_per_param: (int) Number of epochs to run for each hyperparameter combination.
    :param device: Device to run the process on.
    :param checkpoint_path: (str) path to checkpoint folder.
    :param retrain_p: (bool) if True, the model will be retrained from beginning.
        If False, the model training will be resumed from the checkpoint.
    :return: (dict(str, float)) Hyperparameter combinations which produced the best result.
    """
    full_dataset = dataloader.dataset

    if retrain_p:
        crt_idx = 0
        list_acc = list()

        dataset_size = len(full_dataset)
        idxs = torch.randperm(dataset_size)
        train_size = 40000
        idx_train = idxs[:train_size]
        idx_valid = idxs[train_size:]

    else:
        checkpoint = torch.load(checkpoint_path)
        crt_idx = checkpoint["param_idx"]
        list_acc = checkpoint["list_acc"]
        idx_train = checkpoint["idx_train"]
        idx_valid = checkpoint["idx_valid"]

    train_dataset = Subset(full_dataset, idx_train)
    val_dataset = Subset(full_dataset, idx_valid)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    checkpoint = {
        "param_idx": crt_idx,
        "idx_train": idx_train,
        "idx_valid": idx_valid,
        "list_acc": list_acc
    }

    while crt_idx < len(list_param_dict):
        dict_params = list_param_dict[crt_idx]
        model = model_class(**dict_params)
        model.to(device)
        optimizer = optimizer_class(params=model.parameters(), lr=lr)
        print("Testing hyperparameters:", dict_params)

        param_acc = train_model(
            model, train_loader, val_loader, criterion, optimizer, epochs_per_param, device, checkpoint_path,
            retrain_p, checkpoint=checkpoint
        )

        list_acc.append(param_acc)
        crt_idx += 1
        retrain_p = True

        checkpoint["param_idx"] = crt_idx
        checkpoint["list_acc"] = list_acc

    return list_acc