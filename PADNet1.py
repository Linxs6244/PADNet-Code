import torch
from torch import nn
import torch.nn.functional as F
from torch import Tensor
from torchsummary import summary
from Net.PADNet.ASA import Adaptive_Spectral_Block_att1 as ASB # ASA block
from thop import profile
import torch.fft

import numpy as np
import math

class Conv2d_cd(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size = 3, stride = 1,
                 padding = 1, dilation=1, groups=1, bias=False, initial_theta=0.8743):

        super(Conv2d_cd, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride,padding, dilation=dilation, groups=groups, bias=bias)
        # self.theta = theta
        self.theta = nn.Parameter(torch.tensor(initial_theta,dtype=torch.float32))

    def forward(self, x):
        out_normal = self.conv(x)
        sig_theta = torch.sigmoid(self.theta)

        if math.fabs(self.theta - 0.0) < 1e-8:
            return out_normal
        else:
            #pdb.set_trace()
            [C_out,C_in, kernel_size,kernel_size] = self.conv.weight.shape
            kernel_diff = self.conv.weight.sum(2).sum(2)
            kernel_diff = kernel_diff[:, :, None, None]
            out_diff = F.conv2d(input=x, weight=kernel_diff, bias=self.conv.bias, stride=self.conv.stride, padding=0, groups=self.conv.groups)

            # return out_normal - self.theta * out_diff
            return out_normal - sig_theta * out_diff

class Conv2d_cd_1(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size = 3, stride = 1,
                 padding = 1, dilation=1, groups=1, bias=False, initial_theta=1.0):

        super(Conv2d_cd_1, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride,padding, dilation=dilation, groups=groups, bias=bias)
        # self.theta = theta
        self.theta = initial_theta

    def forward(self, x):
        out_normal = self.conv(x)

        if math.fabs(self.theta - 0.0) < 1e-8:
            return out_normal
        else:
            #pdb.set_trace()
            [C_out,C_in, kernel_size,kernel_size] = self.conv.weight.shape
            kernel_diff = self.conv.weight.sum(2).sum(2)
            kernel_diff = kernel_diff[:, :, None, None]
            out_diff = F.conv2d(input=x, weight=kernel_diff, bias=self.conv.bias, stride=self.conv.stride, padding=0, groups=self.conv.groups)

            return out_normal - self.theta * out_diff


class HPF_attention(nn.Module):
    def __init__(self, in_channels=1,kernels=[3,5,7], kernel_size=3):
        super(HPF_attention, self).__init__()
        self.block1 = nn.Sequential(
            Conv2d_cd(in_channels,10,kernel_size=3,padding=1,stride=1),
            nn.BatchNorm2d(10),
        )
        self.block2 = nn.Sequential(
            Conv2d_cd(in_channels,10,kernel_size=5,padding=2,stride=1),
            nn.BatchNorm2d(10),
        )
        self.block3 = nn.Sequential(
            Conv2d_cd(in_channels,10, kernel_size=7, padding=3, stride=1),
            nn.BatchNorm2d(10),
        )

        self.att = ASB(30)


    def forward(self, x):
        out1 = self.block1(x)
        out2= self.block2(x)
        out3 = self.block3(x)
        out = torch.cat([out1,out2,out3],dim=1)
        att_out = self.att(out)
        out = out * att_out

        return out


class Style_Pool(nn.Module):
    def __init__(self, eps=1e-5):
        super(Style_Pool, self).__init__()
        self.eps = eps

    def forward(self, x):
        N, C, _, _ = x.size()

        avgpool = x.view(N, C, -1).mean(dim=2, keepdim=True)
        varpool = x.view(N, C, -1).var(dim=2, keepdim=True) + self.eps
        stdpool = varpool.sqrt()
        t = torch.cat((avgpool, stdpool), dim=1)
        return t

class Convbn(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernels: [int, tuple], stride: int, padding: int,
                 bias: bool):
        super(Convbn, self).__init__()
        self.Conv = nn.Conv2d(in_channels, out_channels, kernels, stride, padding, dilation=1, groups=1, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, input):
        out = self.Conv(input)
        out = self.bn(out)
        out = self.relu(out)
        return out


class ResNet_block(nn.Module):
    def __init__(self, num_input: int, num_output: int, stride):
        super(ResNet_block, self).__init__()
        self.stride = stride
        self.residual = nn.Sequential(
            Convbn(in_channels=num_input, out_channels=num_output, kernels=3, stride=self.stride, padding=1, bias=True),
            nn.Conv2d(num_output, num_output, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_output),
            )
        self.expand = nn.Sequential(
            nn.Conv2d(num_input, num_output, kernel_size=1, stride=self.stride),
            nn.BatchNorm2d(num_output)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, input):
        x = input
        out = self.residual(x)
        # if self.stride == 1 and x.shape == out.shape:
        #     out += x
        # else:
        #     out = self.expand(x) + out
        out = self.relu(out)
        return out

class DBFEM(nn.Module):
    def __init__(self, num_input: int, num_output: int, stride):
        super(DBFEM, self).__init__()
        self.stride = stride
        self.chanels = num_input //2

        self.pwconv1 = nn.Conv2d(num_input,num_input//2,1,1,0,bias=False)
        self.pwconv2 = nn.Conv2d(num_input,num_input//2,1,1,0,bias=False)

        self.restnet = ResNet_block(self.chanels, self.chanels, self.stride)
        self.cdc = nn.Sequential(
            Conv2d_cd_1(self.chanels, self.chanels),
            nn.BatchNorm2d(self.chanels),
            nn.ReLU()
        )


    def forward(self, input):
        x = input
        x1,x2 = self.pwconv1(x),self.pwconv2(x)
        x1 = self.restnet(x1)
        x2 = self.cdc(x2)
        out = torch.cat([x1,x2],dim=1)
        out = x + out

        return out


# PADNet
class CDC_Net(nn.Module):
    def __init__(self):
        super(CDC_Net, self).__init__()
        # Proprecessing
        self.pre = HPF_attention()
        self.Pre_conv_1 = Convbn(30, 64, 1, 1, 0, bias=False)
        # Truncation, threshold = 3
        self.TLU = nn.Hardtanh(-3, 3) # SN0.2
        # self.TLU = nn.PReLU()
        # Feasture exact
        self.conv_1 = Convbn(64, 32, 1, 1, 0, bias=False)
        self.ResNet1 = ResNet_block(32, 32, 1)
        self.ResNet2 = ResNet_block(32, 32, 1)
        self.conv_3_1 = Convbn(32, 16, 3, 1, 1, bias=True)
        self.downsample1 = nn.AvgPool2d(3, 2, 1)
        self.ResNet3 = DBFEM(16, 16, 1)
        self.conv_3_2 = Convbn(16, 32, 3, 1, 1, bias=True)
        self.downsample2 = nn.AvgPool2d(3, 2, 1)
        self.ResNet4 = DBFEM(32, 32, 1)
        self.conv_3_3 = Convbn(32, 64, 3, 1, 1, bias=True)
        self.downsample3 = nn.AvgPool2d(3, 2, 1)
        self.PConv1 = DBFEM(64,64,1)
        # Stylepooling
        self.StylePool = Style_Pool()
        # classifier
        self.fc = nn.Linear(64 * 2, 2)

    def forward(self, input):
        # Proprecessing
        out = self.pre(input)
        out = self.Pre_conv_1(out)
        out = self.TLU(out)
        # Feasture exact
        out = self.conv_1(out)
        out = self.ResNet1(out)
        out = self.ResNet2(out)
        out = self.conv_3_1(out)
        out = self.downsample1(out)
        out = self.ResNet3(out)
        out = self.conv_3_2(out)
        out = self.downsample2(out)
        out = self.ResNet4(out)
        out = self.conv_3_3(out)
        out = self.downsample3(out)
        out = self.PConv1(out)
        # Stylepooling
        out = self.StylePool(out)
        out = out.view(out.size(0), -1)
        # FC
        output = self.fc(out)
        return output

def count_parameters(model):
    return sum(p.numel() for p in model.pre.parameters() if p.requires_grad)

if __name__ == '__main__':

    # model = GFS_Net().cuda()
    model = CDC_Net().cuda()
    print(model)
    # stat(model, (1, 256, 256))
    summary(model, (1, 256,256))
    print(count_parameters(model))
    x = torch.randn([1, 1, 256, 256],dtype=torch.float32)
    x = x.cuda()
    flops, params = profile(model, (x,))
    print('flops: ', flops / 1000000000, 'params: ', params)


