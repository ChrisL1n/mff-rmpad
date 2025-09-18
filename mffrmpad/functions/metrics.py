import torch

from ..utils import jaccard_overlap


def  precision_function():
    def calculate_precision(prediction, reference, min_iou=0.3):
        # Compute precision
        iou = jaccard_overlap(torch.Tensor(prediction),
                              torch.Tensor(reference))
        max_iou, _ = iou.max(1)
        true_positive = (max_iou >= min_iou).sum().item()
        false_positive = len(prediction) - true_positive
        precision = true_positive / (true_positive + false_positive)

        return precision

    return calculate_precision


def recall_function():
    def calculate_recall(prediction, reference, min_iou=0.3):
        # Compute recall
        iou = jaccard_overlap(torch.Tensor(prediction),
                              torch.Tensor(reference))
        max_iou, _ = iou.max(1)
        true_positive = (max_iou >= min_iou).sum().item()
        false_negative = len(reference) - true_positive
        recall = true_positive / (true_positive + false_negative)

        return recall

    return calculate_recall


def f1_function():
    def calculate_f1_score(prediction, reference, min_iou=0.3):
        # Compute precision, recall, f1_score
        iou = jaccard_overlap(torch.Tensor(prediction),
                              torch.Tensor(reference))
        max_iou, _ = iou.max(1)
        true_positive = (max_iou >= min_iou).sum().item()
        false_positive = len(prediction) - true_positive
        false_negative = len(reference) - true_positive
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / (true_positive + false_negative)
        if precision == 0 or recall == 0:
            f1_score = 0
        else:
            f1_score = 2 * precision * recall / (precision + recall)

        return f1_score

    return calculate_f1_score
