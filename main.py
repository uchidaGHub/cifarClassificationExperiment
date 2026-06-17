# これはサンプルの Python スクリプトです。

# Shift+F10 を押して実行するか、ご自身のコードに置き換えてください。
# Shift を2回押す を押すと、クラス/ファイル/ツールウィンドウ/アクション/設定を検索します。
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models

from dataset import cifar10_tr_std_loader, cifar10_test_loader, cifar10_tr_flipcrop_loader
from model import LogisticRegressionNN, SimpleNN, Conv2NN, Conv3NN, FinalConvNN
from utils import train_model_monitor, plot_learning_curve, evaluate_model, cross_validation


def print_hi(name):
    # スクリプトをデバッグするには以下のコード行でブレークポイントを使用してください。
    print(f'Hi, {name}')  # Ctrl+F8を押すとブレークポイントを切り替えます。


def test(device, training_mode):
    """
    Run test code to check if everything works.
    :param device: device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/test.pth"
    checkpoint_path = "models/checkpoints/test_checkpoint.pth"
    model = LogisticRegressionNN()
    model.to(device)

    if training_mode != 2:
        ce_loss = nn.CrossEntropyLoss()
        sgd = optim.SGD(params=model.parameters(), lr=0.01)
        retrain_p = training_mode == 0

        print("Start Training Model")
        list_acc_train, list_acc_test = train_model_monitor(
            model, cifar10_tr_std_loader, cifar10_test_loader, ce_loss, sgd, 5, device,
            checkpoint_path, retrain_p
        )

        model_acc = list_acc_test[-1]
        plot_learning_curve(list_acc_train, list_acc_test)

        torch.save(model.state_dict(), model_path)

    else:
        model.load_state_dict(torch.load(model_path))
        model_acc = evaluate_model(model, cifar10_test_loader, device)

    print("Model Accuracy =", model_acc)


def model_exp(
        device, training_mode, model, optimizer, model_path, checkpoint_path, figure_path,
        train_loader=cifar10_tr_std_loader
):
    """
    Run experiment of training model, and evaluate it with learning curve plotted.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    :param model: Model to train and evaluate.
    :param optimizer: Optimizer algorithm for training.
    :param model_path: Path to save the trained model.
    :param checkpoint_path: Path to save or load the model checkpoint.
    :param figure_path: (str) Path to save the plot figure.
    :param train_loader: Dataloader used to load the training dataset.
    """
    if training_mode not in [0, 1, 2]:
        return ValueError(f"Received training_mode={training_mode}; must be one of 0, 1, or 2.")

    if training_mode == 2 and not os.path.exists(model_path):
        return ValueError(f"training_mode=2, but the path to model: '{model_path}' does not exist")

    if training_mode == 1 and not os.path.exists(checkpoint_path):
        return ValueError(f"training_mode=1, but the path to checkpoint: '{checkpoint_path}' does not exist")

    if training_mode != 2:
        ce_loss = nn.CrossEntropyLoss()
        retrain_p = training_mode == 0

        print("Start Training Model")
        list_acc_train, list_acc_test = train_model_monitor(
            model, train_loader, cifar10_test_loader, ce_loss, optimizer, 100, device,
            checkpoint_path, retrain_p
        )

        model_acc = list_acc_test[-1]
        plot_learning_curve(list_acc_train, list_acc_test, figure_path)

        torch.save(model.state_dict(), model_path)

    else:
        model.load_state_dict(torch.load(model_path))
        model_acc = evaluate_model(model, cifar10_test_loader, device)

    print("Model Accuracy =", model_acc)


def exp1(device, training_mode):
    """
    Experiment 1: Classification using simple LR model.
    100 epochs with SGD optimizer on simple dataset.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/lr_model.pth"
    checkpoint_path = "models/checkpoints/lr_model_checkpoint.pth"
    model = LogisticRegressionNN()
    model.to(device)
    optimizer = optim.SGD(params=model.parameters(), lr=0.01)
    figure_path = "figures/lr_curve.png"
    model_exp(device, training_mode, model, optimizer, model_path, checkpoint_path, figure_path)


def exp2(device, retrain_p):
    """
    Experiment 2: Finding optimal parameters for FC only NN model by CV.
    :param device: Device to use.
    :param retrain_p (bool): If True: CV will be run from beginning.
        If False: CV will be resumed from the checkpoint.
    """
    model_class = SimpleNN
    criterion = nn.CrossEntropyLoss()
    optimizer_class = optim.SGD
    lr = 0.01
    epochs_per_param = 20
    checkpoint_path = "models/checkpoints/fc_model_cv.pth"

    list_param_dict = [
        {"out1": 1024, "out2": 512},
        {"out1": 512, "out2": 256},
        {"out1": 256, "out2": 128},
        {"out1": 128, "out2": 64}
    ]

    if not retrain_p and not os.path.exists(checkpoint_path):
        return ValueError(f"retrain=False, but the path to checkpoint: '{checkpoint_path}' does not exist")

    list_acc = cross_validation(
        model_class, list_param_dict, cifar10_tr_std_loader, criterion, optimizer_class, lr, epochs_per_param,
        device, checkpoint_path, retrain_p
    )

    print("list_acc =", list_acc)


def exp3(device, training_mode):
    """
    Experiment 3: Classification using NN model which only contains fully connected and ReLU layers.
    100 epochs with SGD optimizer on simple dataset.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/fc_model.pth"
    checkpoint_path = "models/checkpoints/fc_model_checkpoint.pth"
    model = SimpleNN(out1=512, out2=256)
    model.to(device)
    optimizer = optim.SGD(params=model.parameters(), lr=0.01)
    figure_path = "figures/fc_curve.png"
    model_exp(device, training_mode, model, optimizer, model_path, checkpoint_path, figure_path)


def exp4(device, retrain_p):
    """
    Experiment 4: Finding optimal parameters for 2 Conv NN model by CV.
    :param device: Device to use.
    :param retrain_p: (bool) If True: CV will be run from beginning.
        If False: CV will be resumed from the checkpoint.
    """
    model_class = Conv2NN
    criterion = nn.CrossEntropyLoss()
    optimizer_class = optim.SGD
    lr = 0.01
    epochs_per_param = 20
    checkpoint_path = "models/checkpoints/conv2_model_cv.pth"

    list_conv_params = [(64, 128), (32, 64), (16, 32)]
    list_fc_params = [128, 64, 32]
    list_param_dict = list()

    for conv1, conv2 in list_conv_params:
        for fc in list_fc_params:
            dict_param = {"c1_out": conv1, "c2_out": conv2, "fc1_out": fc}
            list_param_dict.append(dict_param)

    if not retrain_p and not os.path.exists(checkpoint_path):
        return ValueError(f"retrain=False, but the path to checkpoint: '{checkpoint_path}' does not exist")

    list_acc = cross_validation(
        model_class, list_param_dict, cifar10_tr_std_loader, criterion, optimizer_class, lr, epochs_per_param,
        device, checkpoint_path, retrain_p
    )

    print("list_acc =", list_acc)


def exp5(device, training_mode):
    """
    Experiment 5: Classification using NN model which contains 2 convolution layers.
    100 epochs with SGD optimizer on simple dataset.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/conv2_model.pth"
    checkpoint_path = "models/checkpoints/conv2_model_checkpoint.pth"
    model = Conv2NN(c1_out=64, c2_out=128, fc1_out=32)
    model.to(device)
    optimizer = optim.SGD(params=model.parameters(), lr=0.01)
    figure_path = "figures/conv2_curve.png"
    model_exp(device, training_mode, model, optimizer, model_path, checkpoint_path, figure_path)


def exp6(device, retrain_p):
    """
    Experiment 6: Finding optimal parameters for 3 Conv NN model by CV.
    :param device: Device to use.
    :param retrain_p: (bool) If True: CV will be run from beginning.
        If False: CV will be resumed from the checkpoint.
    """
    model_class = Conv3NN
    criterion = nn.CrossEntropyLoss()
    optimizer_class = optim.SGD
    lr = 0.01
    epochs_per_param = 20
    checkpoint_path = "models/checkpoints/conv3_model_cv.pth"

    list_param_dict = [{"fc1_out": 128}, {"fc1_out": 64}, {"fc1_out": 32}]

    if not retrain_p and not os.path.exists(checkpoint_path):
        return ValueError(f"retrain=False, but the path to checkpoint: '{checkpoint_path}' does not exist")

    list_acc = cross_validation(
        model_class, list_param_dict, cifar10_tr_std_loader, criterion, optimizer_class, lr, epochs_per_param,
        device, checkpoint_path, retrain_p
    )

    print("list_acc =", list_acc)


def exp7(device, training_mode):
    """
    Experiment 7: Classification using NN model which contains 3 convolution layers.
    100 epochs with SGD optimizer on simple dataset.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/conv3_model.pth"
    checkpoint_path = "models/checkpoints/conv3_model_checkpoint.pth"
    model = Conv3NN(fc1_out=32)
    model.to(device)
    optimizer = optim.SGD(params=model.parameters(), lr=0.01)
    figure_path = "figures/conv3_curve.png"
    model_exp(device, training_mode, model, optimizer, model_path, checkpoint_path, figure_path)


def exp8(device, retrain_p):
    """
    Experiment 8: Finding optimal parameters for 3 Conv NN model by CV using Adam optimizer.
    :param device: Device to use.
    :param retrain_p: (bool) If True: CV will be run from beginning.
        If False: CV will be resumed from the checkpoint.
    """
    model_class = Conv3NN
    criterion = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam
    lr = 0.001
    epochs_per_param = 20
    checkpoint_path = "models/checkpoints/conv3_model_adam_cv.pth"

    list_param_dict = [{"fc1_out": 128}, {"fc1_out": 64}, {"fc1_out": 32}]

    if not retrain_p and not os.path.exists(checkpoint_path):
        return ValueError(f"retrain=False, but the path to checkpoint: '{checkpoint_path}' does not exist")

    list_acc = cross_validation(
        model_class, list_param_dict, cifar10_tr_std_loader, criterion, optimizer_class, lr, epochs_per_param,
        device, checkpoint_path, retrain_p
    )

    print("list_acc =", list_acc)


def exp9(device, training_mode):
    """
    Experiment 9: Classification using NN model which contains 3 convolution layers.
    100 epochs with Adam optimizer on simple dataset.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/conv3_adam_model.pth"
    checkpoint_path = "models/checkpoints/conv3_adam_model_checkpoint.pth"
    model = Conv3NN(fc1_out=32)
    model.to(device)
    optimizer = optim.Adam(params=model.parameters(), lr=0.001)
    figure_path = "figures/conv3_adam_curve.png"
    model_exp(device, training_mode, model, optimizer, model_path, checkpoint_path, figure_path)


def exp10(device, retrain_p):
    """
    Experiment 10: Finding optimal parameters for Final Convolution model by CV using Adam optimizer.
    :param device: Device to use.
    :param retrain_p: (bool) If True: CV will be run from beginning.
        If False: CV will be resumed from the checkpoint.
    """
    model_class = FinalConvNN
    criterion = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam
    lr = 0.001
    epochs_per_param = 20
    checkpoint_path = "models/checkpoints/final_model_cv.pth"

    list_param_dict = [{"fc1_out": 128}, {"fc1_out": 64}, {"fc1_out": 32}]

    if not retrain_p and not os.path.exists(checkpoint_path):
        return ValueError(f"retrain=False, but the path to checkpoint: '{checkpoint_path}' does not exist")

    list_acc = cross_validation(
        model_class, list_param_dict, cifar10_tr_std_loader, criterion, optimizer_class, lr, epochs_per_param,
        device, checkpoint_path, retrain_p
    )

    print("list_acc =", list_acc)


def exp11(device, training_mode):
    """
    Experiment 11: Classification using the Final Convolution model.
    100 epochs with Adam optimizer on simple dataset.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/final_model.pth"
    checkpoint_path = "models/checkpoints/final_model_checkpoint.pth"
    model = FinalConvNN(fc1_out=128)
    model.to(device)
    optimizer = optim.Adam(params=model.parameters(), lr=0.001)
    figure_path = "figures/final_curve.png"
    model_exp(device, training_mode, model, optimizer, model_path, checkpoint_path, figure_path)


def exp12(device, training_mode):
    """
    Experiment 12: Classification using the Final Convolution model.
    100 epochs with Adam optimizer on dataset which are flipped and cropped randomly.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/final_model2.pth"
    checkpoint_path = "models/checkpoints/final_model2_checkpoint.pth"
    model = FinalConvNN(fc1_out=128)
    model.to(device)
    optimizer = optim.Adam(params=model.parameters(), lr=0.001)
    figure_path = "figures/final2_curve.png"

    model_exp(
        device,
        training_mode, model,
        optimizer, model_path,
        checkpoint_path,
        figure_path,
        train_loader=cifar10_tr_flipcrop_loader
    )


def exp13(device, training_mode):
    """
    Experiment 13: Classification using pretrained RESNET18 model.
    100 epochs with Adam optimizer on dataset which are flipped and cropped randomly.
    :param device: Device to use.
    :param training_mode (int): One of 0, 1, or 2.
        If 0: Model will be trained from beginning.
        If 1: Model training will be resumed from the checkpoint.
        If 2: Model will not be trained, and evaluated directly.
    """
    model_path = "models/resnet18_model.pth"
    checkpoint_path = "models/checkpoints/resnet18_model_checkpoint.pth"

    model = models.resnet18(pretrained=True)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 10)
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.to(device)

    optimizer = optim.Adam(params=model.parameters(), lr=0.001)
    figure_path = "figures/resnet18_curve.png"

    model_exp(
        device,
        training_mode, model,
        optimizer, model_path,
        checkpoint_path,
        figure_path,
        train_loader=cifar10_tr_flipcrop_loader
    )


LIST_EXPS = [exp1, exp2, exp3, exp4, exp5, exp6, exp7, exp8, exp9, exp10, exp11, exp12, exp13]
LIST_EXP_CV_IDX = [1, 3, 5, 7, 9]


def input_num(min_num, max_num):
    """
    Let user select number out of above list of numbers.
    :param min_num: Minimum of valid numbers.
    :param max_num: Maximum of valid numbers.
    :return: Selected number.
    """
    selected_num = min_num - 1

    while selected_num < min_num or selected_num > max_num:
        selected_num = int(input(f"Enter {min_num} - {max_num}: "))

        if selected_num < min_num or selected_num > max_num:
            print("Not a valid number, select again.")

    print()

    return selected_num



# ガター内の緑色のボタンを押すとスクリプトを実行します。
if __name__ == '__main__':
    print("PyTorch version: ", torch.__version__)
    print("CUDA available: ", torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Execution Time = 116.97665969999798
    #device = torch.device("cpu") # Execution Time = 217.60616919999302

    print("Using device: ", device)
    print()

    print("Select an experiment to run:")
    print("1. Training Logistic Regression Model")
    print("2. CV for Fully Connected NN Model")
    print("3. Training Fully Connected NN Model")
    print("4. CV for 2 Conv NN Model")
    print("5. Training 2 Conv NN Model")
    print("6. CV for 3 Conv NN Model")
    print("7. Training 3 Conv NN Model")
    print("8. CV for 3 Conv NN Model with Adam optimizer")
    print("9. Training 3 Conv NN Model with Adam optimizer")
    print("10. CV for Conv BN NN Model")
    print("11. Training Conv BN NN Model")
    print("12. Training Conv BN NN Model with flipped and cropped dataset")
    print("13. Training ResNet18 Model")

    exp_num = input_num(1, len(LIST_EXPS)) - 1

    if exp_num in LIST_EXP_CV_IDX:
        print("Continue from checkpoint?:")
        print("1. Yes, continue from checkpoint.")
        print("2. No, restart from beginning.")

        retrain_p = input_num(1, 2) == 2
        exp = LIST_EXPS[exp_num]
        exp(device, retrain_p)
    else:
        print("Select one:")
        print("1. Train from beginning.")
        print("2. Resume training from checkpoint.")
        print("3. Evaluate trained model.")

        training_mode = input_num(1, 3) - 1
        exp = LIST_EXPS[exp_num]
        exp(device, training_mode)




# PyCharm のヘルプは https://www.jetbrains.com/help/pycharm/ を参照してください
