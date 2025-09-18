import torch
import torch.nn.functional as F

from .simple_loss import SimpleLoss


class FocalLoss(SimpleLoss):

    def __init__(self,
                 number_of_classes,
                 device,
                 lambda_loss=0.5,
                 alpha=0.25,
                 gamma=2,
                 ):
        super(FocalLoss, self).__init__(
            number_of_classes=number_of_classes,
            device=device,
            lambda_loss=lambda_loss)
        self.device = device
        self.number_of_classes = number_of_classes + 1  # eventlessness
        self.alpha = alpha
        self.gamma = gamma

    def get_classification_loss(self, index, classifications,
                                classifications_target):
        index_expanded = index.unsqueeze(2).expand_as(classifications)

        cross_entropy = F.cross_entropy(
            classifications[index_expanded.gt(0)
                            ].view(-1, self.number_of_classes),
            classifications_target[index.gt(0)],
            reduction="none",
        )
        pt = torch.exp(-cross_entropy)
        loss_classification = (
            self.alpha * ((1 - pt) ** self.gamma) * cross_entropy).sum()
        return loss_classification
