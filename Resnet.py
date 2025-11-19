#!/usr/bin/env python


import torch.nn as nn
import torch.nn.init as init
import torch
import cv2
import math

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU())
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels))
        self.downsample = downsample
        self.relu = nn.ReLU()
        self.out_channels = out_channels

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.downsample:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out




class ResNet(nn.Module):
    def __init__(self, block, layers):
        super(ResNet, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU())
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer0 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer1 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer2 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer3 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc = nn.Linear(2048, 1)
        self.relu = nn.ReLU()
        init.xavier_uniform_(self.fc.weight)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=stride),
                nn.BatchNorm2d(planes),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc(x))
        return x


class predict_model():
    def __init__(self, lr=0.001):
        self.learning_rate = lr
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = ResNet(ResidualBlock, [2, 2, 2, 2]).to(self.device)
        # Loss and optimizer
        self.criterion = nn.L1Loss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.model.load_state_dict(torch.load('ckpt/resnet.pt',map_location=torch.device('cpu')))
        self.model.eval()
        print("Resnet model loaded")

    def predict(self, m, frontier, goal):
        resol_x = 256/m.shape[0]
        resol_y = 256/m.shape[1]
        map = cv2.resize(m, (256, 256), interpolation=cv2.INTER_NEAREST_EXACT)
        image = torch.zeros((3, map.shape[0], map.shape[1]))
        image[0, :, :] = torch.from_numpy(map)
        image[0, image[0, :, :] == 1] = 255
        image[0, image[0, :, :] == 0] = 100
        image[2, math.floor(frontier[0]*resol_x), math.floor(frontier[1]*resol_y)] = 255
        image[1, math.floor(goal[0]*resol_x), math.floor(goal[1]*resol_y)] = 255
        im = image.to(self.device)
        outputs = self.model(torch.reshape(im, (1, im.shape[0], im.shape[1], im.shape[2])))

        return outputs[0].cpu().detach().numpy()

