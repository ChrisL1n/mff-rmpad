from collections import OrderedDict
import torch.nn as nn

from mffrmpad.functions import Detection
from mffrmpad.models.base import BaseNet, get_overlerapping_default_events
from mffrmpad.models.res_cbam import ResBlock_CBAM


class MFF_RMPAD(BaseNet):

    def __init__(
        self,
        input_shape,
        number_of_classes,
        detection_parameters,
        default_event_sizes,
        pdrop=0.1,
        k_max=6,
        k_select=5,
    ):
        super(MFF_RMPAD, self).__init__()
        self.number_of_channels, self.window_size = input_shape
        print("Window size：",self.window_size)
        # 类别数量
        self.number_of_classes = number_of_classes + 1  # eventness, real events
        print("Number of classes：",self.number_of_classes)
        detection_parameters["number_of_classes"] = self.number_of_classes
        self.detector = Detection(**detection_parameters)

        self.k_max = k_max
        self.k_select = k_select

        # Localizations to default tensor
        self.localizations_default = get_overlerapping_default_events(
            window_size=self.window_size,
            default_event_sizes=default_event_sizes
        )

        print("Number of channels：",self.number_of_channels)

        # model
        # MFF Module
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    OrderedDict([
                        ("conv_{}".format(k), nn.Conv2d(
                            in_channels=4 * (2 ** (k - 1)) if k > 1 else 1,
                            out_channels=4 * (2 ** k),
                            kernel_size=(1, 3),
                            padding=(0, 1),
                            stride=1
                        )),
                        ("batchnorm_{}".format(k), nn.BatchNorm2d(4 * (2 ** k))),
                        ("relu_{}".format(k), nn.ReLU()),
                        ("max_pooling_{}".format(k), nn.MaxPool2d(kernel_size=(1, 2),stride=(1,2))),
                    ])
                ) for k in range(1, self.k_max+1)
            ]
        )

        self.conv_blocks = list(self.blocks.children())

        # self.layer1 = nn.Sequential(*layers[0])
        # self.layer2 = nn.Sequential(*layers[1])
        # self.layer3 = nn.Sequential(*layers[2])
        # self.layer4 = nn.Sequential(*layers[3])
        # self.layer5 = nn.Sequential(*layers[4])
        # self.layer6 = nn.Sequential(*layers[5])

        self.laterals = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=4 * (2 ** k), out_channels=256, kernel_size=1
                ) for k in range(1, self.k_max+1)
            ]
        )

        # self.lateral6 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=1)
        # self.lateral5 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=1)
        # self.lateral4 = nn.Conv2d(in_channels=64, out_channels=256, kernel_size=1)
        # self.lateral3 = nn.Conv2d(in_channels=32, out_channels=256, kernel_size=1)
        # self.lateral2 = nn.Conv2d(in_channels=16, out_channels=256, kernel_size=1)
        # self.lateral1 = nn.Conv2d(in_channels=8, out_channels=256, kernel_size=1)

        self.upsamples = nn.ModuleList(
            [
                nn.ConvTranspose2d(in_channels=4 * (2 ** self.k_max), out_channels=4 * (2 ** self.k_max), kernel_size=(2, 4),
                                   stride=2, padding=1),
                nn.ConvTranspose2d(in_channels=4 * (2 ** self.k_max), out_channels=4 * (2 ** self.k_max), kernel_size=(2, 4),
                                   stride=2, padding=1),
                nn.ConvTranspose2d(in_channels=4 * (2 ** self.k_max), out_channels=4 * (2 ** self.k_max), kernel_size=(2, 4),
                                   stride=2, padding=1),
                nn.ConvTranspose2d(in_channels=4 * (2 ** self.k_max), out_channels=4 * (2 ** self.k_max), kernel_size=(2, 5),
                                   stride=2, padding=1),
                nn.ConvTranspose2d(in_channels=4 * (2 ** self.k_max), out_channels=4 * (2 ** self.k_max), kernel_size=(4, 5),
                                   stride=2, padding=1)
            ]
        )
        # self.upsample5 = nn.ConvTranspose2d(in_channels=256, out_channels=256, kernel_size=(4, 5), stride=2, padding=1)
        # self.upsample4 = nn.ConvTranspose2d(in_channels=256, out_channels=256, kernel_size=(2, 5), stride=2, padding=1)
        # self.upsample3 = nn.ConvTranspose2d(in_channels=256, out_channels=256, kernel_size=(2, 4), stride=2, padding=1)
        # self.upsample2 = nn.ConvTranspose2d(in_channels=256, out_channels=256, kernel_size=(2, 4), stride=2, padding=1)
        # self.upsample1 = nn.ConvTranspose2d(in_channels=256, out_channels=256, kernel_size=(2, 4), stride=2, padding=1)

        self.smooth = nn.Conv2d(in_channels=4 * (2 ** self.k_max), out_channels=4 * (2 ** self.k_max), kernel_size=3, stride=1, padding=1)
        #
        # self.smooth6 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        # self.smooth5 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        # self.smooth4 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        # self.smooth3 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        # self.smooth2 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)
        # self.smooth1 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1)

        # RMPA Module
        self.expasion = 4
        self.res_cbam = ResBlock_CBAM(in_places=4 * (2 ** (self.k_max)),places=(2 ** (self.k_max)))

        self.last_conv1 = nn.Conv2d(in_channels=self.expasion * (2 ** (self.k_max)),
                                    out_channels=4 * (2 ** (self.k_max + 1)),
                                    kernel_size=(1,3),padding=(0,1))
        self.batchnorm1 = nn.BatchNorm2d(4 * (2 ** (self.k_max + 1)))
        self.relu1 = nn.ReLU()
        self.maxpool1 = nn.MaxPool2d(kernel_size=(1, 2),stride=(1,2))

        self.res_cbam2 = ResBlock_CBAM(in_places=4 * (2 ** (self.k_max + 1)),places=(2 ** (self.k_max + 1)))
        self.last_conv2 = nn.Conv2d(in_channels=4 * (2 ** (self.k_max + 1)),
                                    out_channels=4 * (2 ** (self.k_max + 2)),
                                    kernel_size=(1, 3), padding=(0, 1))

        self.batchnorm2 = nn.BatchNorm2d(4 * (2 ** (self.k_max + 2)))
        self.relu2 = nn.ReLU()
        self.maxpool2 = nn.MaxPool2d(kernel_size=(1,2))

        # Localization and Classification Module
        self.dropout = nn.Dropout(pdrop)
        self.localizations = nn.Conv2d(
            in_channels=4 * (2 ** (self.k_max + 2)),
            out_channels=2 * len(self.localizations_default),
            # Fixed kernel size due to not divisible
            kernel_size=(self.number_of_channels+1,  int(self.window_size / (2 ** (self.k_select + 2)))+2),
            padding=(0, 1)
        )

        self.classifications = nn.Conv2d(
            in_channels=4 * (2 ** (self.k_max + 2)),
            out_channels=self.number_of_classes * len(self.localizations_default),
            # Fixed kernel size due to not divisible
            kernel_size=(self.number_of_channels+1, int(self.window_size / (2 ** (self.k_select + 2)))+2),
            padding=(0, 1)
        )


    def forward(self, x):

        batch = x.size(0)

        x = x.view(batch, 1, self.number_of_channels, -1)

        layers = []
        for i in range(self.k_max):
            layers.append(nn.Sequential(*self.conv_blocks[i]))

        c_i = [layers[0](x)]
        for i in range(1, self.k_max):
            c_i.append(layers[i](c_i[-1]))

        lateral_i = []
        for i, lateral in enumerate(self.laterals):
            lateral_i.append(lateral(c_i[i]))

        u_i = [lateral_i[-1]]
        for i in range(self.k_max-1, 0, -1):
            u_current = lateral_i[i-1] + self.upsamples[i-1](u_i[0])
            u_i.insert(0, u_current)

        u3 = u_i[-4]

        c3_l = lateral_i[-4]

        # p_i = self.smooth(u_i[self.k_max - self.k_select])

        p3 = self.smooth(u_i[self.k_select-1])
        # p3 = self.smooth(u3)

        x = self.res_cbam(p3)
        x = self.maxpool1(self.relu1(self.batchnorm1(self.last_conv1(x))))
        x = self.maxpool2(self.relu2(self.batchnorm2(self.last_conv2(self.res_cbam2(x)))))

        x = self.dropout(x)
        localizations = self.localizations(x).squeeze().view(batch, -1, 2)
        classifications = self.classifications(x).squeeze().view(batch, -1, self.number_of_classes)

        return localizations, classifications, self.localizations_default