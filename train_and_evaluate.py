import torch

from mffrmpad.utils import Compose
from mffrmpad.datasets import BalancedEventDataset as dataset
from mffrmpad.models import MFF_RMPAD as model
from mffrmpad.datasets import get_train_validation_test
from mffrmpad.trainers import trainers
from mffrmpad.preprocessing import GaussianNoise, RescaleNormal, Invert

seed = 2025

h5_directory = 'data/h5_MASS'

train, validation, test = get_train_validation_test(h5_directory,
                                                    percent_test=25,
                                                    percent_validation=33,
                                                    seed=seed)

print("Number of records train:", len(train))
print("Number of records validation:", len(validation))
print("Number of records test:", len(test))

window = 30  # window duration in seconds
ratio_positive = 0.5  # When creating the batch, sample containing at least one spindle will be drawn with that probability

fs = 200

signals = [
    {
        'h5_path': '/eeg',
        'fs': 200,
        'processing': {
            "type": "clip_and_normalize",
            "args": {
                "min_value": -150,
                "max_value": 150,
            }
        }
    },
]

events = [
    {
        # 'name': 'KC',
        # 'h5_path': 'KC',
        "name": "SpindleE1",
        "h5_path": "SpindleE1",
    },
]

dataset_parameters = {
    "h5_directory": h5_directory,
    "signals": signals,
    "events": events,
    "window": window,
    "fs": fs,
    "ratio_positive": ratio_positive,
    "n_jobs": -1,
    "cache_data": True,
}

dataset_validation = dataset(records=validation, **dataset_parameters)
dataset_test = dataset(records=test, **dataset_parameters)

dataset_parameters_train = {
    "transformations": Compose([
        GaussianNoise(),
        RescaleNormal(),
        Invert(),
    ])
}
dataset_parameters_train.update(dataset_parameters)
dataset_train = dataset(records=train, **dataset_parameters_train)

default_event_sizes = [0.7, 1, 1.3]
k_max = 6
k_select = 5
kernel_size = 5
probability_dropout = 0.1
device = torch.device("gpu")

sampling_frequency = dataset_train.fs

net_parameters = {
    "detection_parameters": {
        "overlap_non_maximum_suppression": 0.5,
        "classification_threshold": 0.7
    },
    "default_event_sizes": [
        default_event_size * sampling_frequency
        for default_event_size in default_event_sizes
    ],
    "k_max": k_max,
    "k_select": k_select,
    "pdrop": probability_dropout,
    "input_shape": dataset_train.input_shape,
    "number_of_classes": dataset_train.number_of_classes,
}

net = model(**net_parameters)
net = net.to(device)

optimizer_parameters = {
    # "lr": 1e-2,
    "lr": 5e-3,
    "weight_decay": 1e-8,
}
loss_specs = {
    "type": "focal",
    "parameters": {
        "number_of_classes": dataset_train.number_of_classes,
        "device": device,
    }
}
epochs = 20

trainer = trainers["adam"](
    net,
    optimizer_parameters=optimizer_parameters,
    loss_specs=loss_specs,
    epochs=epochs,
)

best_net_train, best_metrics_train, best_threshold_train = trainer.train(
    dataset_train,
    dataset_validation,
)
