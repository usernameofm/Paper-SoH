import torch
import torch.nn as nn

class CNNnet(nn.Module):
    def __init__(self):
        super(CNNnet, self).__init__()
        self.C1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1)
        self.BatNorm1 = nn.BatchNorm2d(num_features=64, eps=1e-05, affine=True)
        self.R2 = nn.ReLU()

        self.C3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.BatNorm2 = nn.BatchNorm2d(num_features=64, eps=1e-05, affine=True)
        self.R4 = nn.ReLU()
        self.M5 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.C6 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.BatNorm3 = nn.BatchNorm2d(num_features=128, eps=1e-05, affine=True)
        self.R7 = nn.ReLU()

        self.C8 = nn.Conv2d(128, 128, kernel_size=(30, 3), stride=1, padding=1)
        self.BatNorm4 = nn.BatchNorm2d(num_features=128, eps=1e-05, affine=True)
        self.R9 = nn.ReLU()
        self.M10 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.C11 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.BatNorm5 = nn.BatchNorm2d(num_features=256, eps=1e-05, affine=True)
        self.R12 = nn.ReLU()

        self.C13 = nn.Conv2d(256, 256, kernel_size=(30, 3), stride=1, padding=1)
        self.R14 = nn.ReLU()
        self.M15 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.C16 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.BatNorm6 = nn.BatchNorm2d(num_features=512, eps=1e-05, affine=True)

        self.R16 = nn.ReLU()

        self.C17 = nn.Conv2d(512, 512, kernel_size=(30, 3), stride=1, padding=1)
        self.R18 = nn.ReLU()
        self.M19 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.LL1 = nn.Linear(512 * 32 * 1, 2048)
        self.DR2 = nn.Dropout(p=0.5)

        self.LL3 = nn.Linear(2048, 1024)
        self.DR4 = nn.Dropout(p=0.5)

        self.LL5 = nn.Linear(1024, 900)
        self.DR6 = nn.Dropout(p=0.5)

    def forward(self, x):

        x = self.C1(x)
        # x = self.BatNorm1(x)
        x = self.R2(x)
        # print(x.shape)

        x = self.C3(x)
        # print(x.shape)
        # x = self.BatNorm2(x)
        x = self.R4(x)
        x = self.M5(x)
        # print(x.shape)

        x = self.C6(x)
        # x = self.BatNorm3(x)
        x = self.R7(x)

        x = self.C8(x)
        # x = self.BatNorm4(x)
        x = self.R9(x)
        x = self.M10(x)

        x = self.C11(x)
        # x = self.BatNorm5(x)
        x = self.R12(x)

        x = self.C13(x)
        x = self.R14(x)
        x = self.M15(x)

        x = self.C16(x)
        # x = self.BatNorm6(x)
        x = self.R16(x)

        x = self.C17(x)
        # print(x.shape)
        x = self.R18(x)
        x = self.M19(x)
        # print(x.shape)

        x = x.view(x.size(0), -1)
        x = self.LL1(x)
        x = self.DR2(x)
        x = self.LL3(x)
        x = self.DR4(x)

        x = self.LL5(x)
        x = self.DR6(x)

        return x

'''
if __name__ == "__main__":
    
    model = CNNnet()
    a = torch.randn(1, 1, 900, 17)
    b = model(a)
    print(b.shape)
'''