# cifarClassificationExperiment
This project is my experiment on different machine learning and neural network classifier on CIFAR10 dataset. 
I did experiments with multiple models. For each models, I did following:
1. Study mathematics of it.
2. Implement it using PyTorch.
3. Train the model, and plot learning curve on both training and test dataset.
4. Compare performance.

## List of Models/Algorithms experimented
- Logistic Regression
- Neural Network with fully connected layers only.
- Neural Network with 2 Convolution Layers.
- Neural Network with 3 Convolution Layers.
- Adam Optimizer.
- Convolutional Neural Network with Batch Normalization Layers.
- Random Flip and Cropping during dataset preprocessing.
- ResNet18 Model.

Specific details of this experiment and findings can be found on the report: "cifarClassificationReport.pdf"

## About Folders/Files
### Folders
- "data": contains CIFAR10 dataset.
- "figures": contains images of learning curves of all trained models.
- "models": contains files of models used during experiment.
- "models/checkpoints": (created during experiments) place to store checkpoints for model training or hyperparameter tuning.
- "models/experiments": contains files which store tables of cross-validation results. 

### Files
- "cifarClassificationReport.pdf": Report which contains specific details of this experiment and result.
- "dataset.py": Contains code to load and preprocess CIFAR10 dataset.
- "main.py": Contains code to run experiments of training models, evaluating trained models, cross-validation, etc.
- "model.py": Contains code for model implementations.
- "utils.py": Contains code for model training, evaluation, plotting learning curves, and cross-validation. 

## How to run
Run "main.py". It will display list of experiments. Then follow instructions on the prompt. 

### Model Training
- During training, progress will be saved to "models/checkpoints" after each iteration of optimization.
- After training is complete, the model will be saved to "models" folder.

### Cross Validation
- CV is done for some models with list of selected hyperparameters.
- The progress will be saved in "models/checkpoints", similarly to model training.
- The CV results will be displayed as list of accuracy scores for each tested hyperparameters, and will NOT be saved. 
