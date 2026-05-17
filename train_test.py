# -*- coding: utf-8 -*-
from __future__ import print_function
from __future__ import division
import argparse
import torch.optim as optim
from torch.backends import cudnn
from torchvision import datasets, transforms
from torch.autograd import Variable
import time
import utils
import logging
import os
from torchsummary import summary
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.autograd import Variable
from utils import Tee,send_email
import sys

scaler = torch.cuda.amp.GradScaler()

# 创建一个解析器——创建 ArgumentParser() 对象,相当于全局变量
parser = argparse.ArgumentParser(description='PyTorch MNIST Example')
#　添加参数——调用 add_argument() 方法添加参数E:\试验记录\ISTS_simple\7\BOSSbaseBOWS2_WOW_1415_0.4
parser.add_argument('--batch-size', type=int, default=16, metavar='N',
                    help='input batch size for training (default: 64)')
parser.add_argument('--test-batch-size', type=int, default=16, metavar='N',
                    help='input batch size for testing (default: 1000)')
parser.add_argument('--epochs', type=int, default=200, metavar='N',
                    help='number of epochs to train (default: 10)')
parser.add_argument('--lr', type=float, default=0.01, metavar='LR',
                    help='learning rate (default: 0.01)')
parser.add_argument('--weight_decay', type=float, default=5e-4, metavar='wd',
                    help='weight_decay (default: 0.001)')
parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                    help='SGD momentum (default: 0.5)')
parser.add_argument('--no-cuda', action='store_true', default=False,
                    help='disables CUDA training')
parser.add_argument('--seed', type=int, default=1, metavar='S',
                    help='random seed (default: 1)')
parser.add_argument('--log-interval', type=int, default=175, metavar='N',
                    help='how many batches to wait before logging training status')  # 跑多少次batch进行一次日志记录
parser.add_argument( '--title',help='Path for saving log',type=str,default=r'padnET_Net2(WOW)实验结果来啦！') # 保存log的地址
parser.add_argument( '--path',help='Path for saving log',type=str,default=r'保存log的地址\\') # 保存log的地址
parser.add_argument( '--dataset',help='Path for saving log',type=str,default=r'# 保存DataSet的地址') # 保存DataSet的地址
parser.add_argument( '-l','--statePath',help='Path for loading model state',type=str,default=r'') # 用于恢复训练（如果没有，则不填 用于恢复训练）
#cuda related　解析参数——使用 parse_args() 解析添加的参数
args = parser.parse_args()
args.cuda = not args.no_cuda and torch.cuda.is_available()
torch.manual_seed(args.seed)
if args.cuda:
    torch.cuda.manual_seed(args.seed)
else:
    args.gpu = None
kwargs = {'num_workers': 0, 'pin_memory': True} if args.cuda else {}
# num_workers 加速bitch_size加载进度，告诉Daterlador需要子进程加载至内存，提高速度，一般设置为可用GPU的四倍。
log_dir = args.path +r'log_dir\\'
pt_path = args.path + r'pt\\'
log_txt = log_dir +r'out.log'
tee = Tee(log_txt)
sys.stdout = tee

test_path = args.dataset +r'test\\' # 测试集路径
valid_path = args.dataset + r'valid\\' # 验证集路径
train_cover_path = args.dataset +r'train\0'
train_stego_path = args.dataset + r'train\1'

print('torch ',torch.__version__)
print('train_path = ', train_cover_path)
print('valid_path = ', valid_path)
print('test_path = ', test_path)
print('train_batch_size = ', args.batch_size)
print('test_batch_size = ', args.test_batch_size)
# transforms.Compose这个类的主要作用是串联多个图片变换的操作。
train_transform = transforms.Compose([utils.AugData(), utils.ToTensor()])
train_data = utils.DatasetPair(train_cover_path, train_stego_path, train_transform)

'''
# torchvision.transforms.Grayscale(num_output_channels=1) 功能：将图片转换为灰度图 
# 参数： num_output_channels- (int) ，当为1时，正常的灰度图，当为3时， 3 channel with r == g == b
# ImageFolder是一个通用的数据加载器，它要求我们以下面这种格式来组织数据集的训练、验证或者测试图片
'''
valid_data = datasets.ImageFolder(valid_path, transform=transforms.Compose([transforms.Grayscale(), transforms.ToTensor()]))
test1_data = datasets.ImageFolder(test_path, transform=transforms.Compose([transforms.Grayscale(), transforms.ToTensor()]))
'''
# 数据集加载，torch.utils.data.DataLoader类来定义一个新的迭代器，用来将自定义的数据读取接口的输出
# 1、dataset，这个就是PyTorch已有的数据读取接口（比如torchvision.datasets.ImageFolder）或者自定义的数据接口的输出，
# 该输出要么是torch.utils.data.Dataset类的对象，要么是继承自torch.utils.data.Dataset类的自定义类的对象。
# 2、batch_size，根据具体情况设置即可。
# 3、shuffle，一般在训练数据中会采用。
'''
train_loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, **kwargs)
valid_loader = torch.utils.data.DataLoader(valid_data, batch_size=args.test_batch_size, shuffle=False, **kwargs)
test1_loader = torch.utils.data.DataLoader(test1_data, batch_size=args.test_batch_size, shuffle=False, **kwargs)
# 记录模型参数日志
# writer = SummaryWriter(log_dir=r'E:\package\W\代码\ISTSNet(1)\ISTSNet\log\ISTSNet_gabor\BOSS\AEECL\0.4bpp\\')
writer = SummaryWriter(log_dir=log_dir)

# 引入模型
from Net.PADNet.PADNet1 import CDC_Net as Net

model = Net()
input = torch.randn(1, 1, 256, 256).cuda()
print(model)
if args.cuda:
    model.cuda()  # 将模型转移到GPU上
cudnn.benchmark = True
writer.add_graph(model, input)  # 保存模型结构
print(summary(model, (1, 256, 256)))

# GFSNet
def init_weights(model):
    if type(model) == nn.Conv2d:
        if model.weight.requires_grad:  # 初始化更新方式，不加该表述实验不收敛
            nn.init.kaiming_normal_(model.weight, mode='fan_in', nonlinearity='relu')
    if type(model) == nn.Linear:
        nn.init.normal_(model.weight, mean=0, std=0.01)
        nn.init.constant_(model.bias.data, val=0)

# shiyao
def initWeights(module):
    import torch.nn as nn
    if type(module) == nn.Conv2d:
        if module.weight.requires_grad:
            nn.init.kaiming_normal_(module.weight.data, mode='fan_in', nonlinearity='relu')
    if type(module) == nn.Linear:
        nn.init.normal_(module.weight, mean=0, std=0.01)
        # nn.init.constant_(model.bias.data, val=0)



model.apply(init_weights)

params = model.parameters()  # .parameters()保存的是模型的Weights和Bais参数的值
params_wd, params_rest = [], []
for param_item in params:
      if param_item.requires_grad:
          (params_wd if param_item.dim() != 1 else params_rest).append(param_item)  # 卷积层中的bias和FC层中的bias，以及BN层不参与权重衰减
param_groups = [{'params': params_wd, 'weight_decay': args.weight_decay}, {'params': params_rest}]
optimizer = optim.SGD(param_groups, lr=args.lr, momentum=args.momentum)  #  设置程序优化器，使用SGD算法优化
#  动态调整学习率函数，milestones为一个数组，gamma为倍数，如果learning rate开始为0.01 ，则当epoch为90时变为0.001
DECAY_EPOCH = [100, 160, 200]
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=DECAY_EPOCH, gamma=0.1)

def train(epoch):
    total_loss = 0
    # 打印当前学习率
    lr_train = (optimizer.state_dict()['param_groups'][0]['lr'])
    print(lr_train)
    # print(model.pre.theta)
    model.train()
    for batch_idx, data in enumerate(train_loader):
        if args.cuda:
            data, label = data['images'].cuda(), data['labels'].cuda()
        data, label = Variable(data), Variable(label)  # 把数据转换成Variable，variable可以封装tensor，计算反向传播梯度时需要将tensor封装在variable中。
        #　计算最后一组有几张图片, 存在计算不能整除的情况，需要重新计算最后一组有几张图片
        if batch_idx == len(train_loader) - 1:
            last_batch_size = len(os.listdir(train_cover_path)) - args.batch_size * (len(train_loader) - 1)  # len(train_loader) ：返回的是len(dataset)/batch_size
            datas = data.view(last_batch_size * 2, 1, 256, 256)
            labels = label.view(last_batch_size * 2)
        else:
            datas = data.view(args.batch_size * 2, 1, 256, 256)  # 对应的每一组需要乘以2，因为每组有一对（有两张图片）
            labels = label.view(args.batch_size * 2)  # 对应每组的标签也需要乘2

        # 将梯度下降的算法的梯度清零，每一个小批量的梯度应该独立
        optimizer.zero_grad()
        # 将图片传入模型训练
        output = model(datas)
        # log_softmax(x,dim)在softmax(softmax实际上就是对输入tensor中的元素按照数值计算了比例)的结果上再做多一次log运算:x指的是输入矩阵,dim指的是归一化的方式，如果为0是对列做归一化，1是对行做归一化。保证所有分类概率和为1
        output1 = F.log_softmax(output, dim=1)
        # 计算损失
        loss = F.nll_loss(output1, labels)
        # 计算总损失
        total_loss = total_loss+loss.item()
        # 反向传播求梯度
        loss.backward()
        # 最后梯度下降算法更新所有参数
        optimizer.step()

        # bitch_size = 8 log_interval = 20 , 每隔160个数据打印一次结果，batch_idx = 1-len(train/bitch_size) = 1——500
        if (batch_idx+1) % args.log_interval == 0:
            # 这里.max(1,keedim=True)[1]的意思是：首先括号里的1代表需要查找每一行的最大值，keepdim=true时对应维度数值被变成1
            b_pred = output.max(dim=1, keepdim=True)[1]
            b_correct = b_pred.eq(labels.view_as(b_pred)).sum().item()
            b_accu = b_correct / (labels.size(0))  # 取labels.size()中的值
            print('Train Epoch: {}/{}\tIneration: [{}/{} ({:.0f}%)]\ttrain_accuracy: {:.6f}\tLoss: {:.6f}'.format(
                    epoch, args.epochs, (batch_idx+1), len(train_loader),
                    100. * (batch_idx+1) / len(train_loader), b_accu, loss.item()))
            writer.add_scalar("train_loss", loss.item(), epoch)
    avgloss = total_loss/len(train_loader)
    print('train Epoch: {}\tavgLoss: {:.6f}'.format(epoch, avgloss))
    writer.add_scalar('train_avgloss', avgloss, epoch)
    # 学习率微调更新所有参数
    scheduler.step()

    # 保存权重
    # 记得修改PARAMS_PATH
    # PARAMS_PATH = r'E:\package\W\代码\ISTSNet(1)\ISTSNet\Params\ISTSNet_gabor\BOSS\AEECL\0.4bpp\\' + str(i) + '.pt'
    PARAMS_PATH = pt_path + str(i) + '.pt'
    all_state = {
        'original_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch
    }
    torch.save(all_state, PARAMS_PATH)

def test(epoch):
    #  不启用 BatchNormalization 和 Dropout，保证BN和dropout不发生变化，pytorch框架会自动把BN和Dropout固定住，不会取平均，而是用训练好的值，不然的话，一旦test的batch_size过小，很容易就会被BN层影响结果。
    model.eval()
    correct = 0.
    # 关闭梯度的计算
    with torch.no_grad():
        for data, target in test1_loader:
            if args.cuda:
                data, target = data.cuda(), target.cuda()
            data, target = Variable(data), Variable(target)
            output = model(data)
            # test_loss += F.nll_loss(F.log_softmax(output, dim=1), target, reduction='sum').item()
            pred = output.max(dim=1, keepdim=True)[1]
            correct += pred.eq(target.view_as(pred)).sum().item()
    # test_loss /= len(test1_loader.dataset)
    accu = float(correct) / len(test1_loader.dataset)

    print('Test set: Accuracy: {}/{} ({:.6f}%)\n'.format(correct, len(test1_loader.dataset), 100. * accu))
    writer.add_scalar('test_acc', accu, epoch)
    return accu

def valid(epoch):
    model.eval()
    valid_loss = 0
    correct = 0.
    with torch.no_grad():
        for data, target in valid_loader:
            if args.cuda:
                data, target = data.cuda(), target.cuda()
            data, target = Variable(data), Variable(target)
            output = model(data)
            valid_loss += F.nll_loss(F.log_softmax(output, dim=1), target,reduction='sum').item()
            pred = output.max(1, keepdim=True)[1]
            #print(pred,target)
            correct += pred.eq(target.view_as(pred)).sum().item()
    valid_loss /= len(valid_loader.dataset)
    print('valid set: Average loss: {:.4f}, Accuracy: {}/{} ({:.6f}%)'.format(
    valid_loss, correct, len(valid_loader.dataset),
    100. * correct / len(valid_loader.dataset)))
    accu = float(correct) / len(valid_loader.dataset)

    writer.add_scalar("valid_loss", valid_loss, epoch)
    writer.add_scalar("valid_accuracy", accu, epoch)
    return accu, valid_loss

def sum(pred,target):
    #此代码不包含统计所有的载体图片和所有载密图像的数量，需要在调用后设置所有载体图像的数量。
    #print(len(target))
    pred = pred.view_as(target)
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    l1 = []
    for i in range(len(target)):
        l1.append(pred[i]+target[i])
    #print(l1.count(0))
    #print(l1.count(2))
    # l1.count(0)即为 正确被判定为载体图像（阴性）的数量。l1.count(2)，即为正确被判定为载密图像（阳性）的数量。l1.count(0)+l1.count(2) 即为判断正确的总个数
    return l1.count(0),l1.count(2),l1.count(0)+l1.count(2)

def valid_mulit(epoch):
    model.eval()
    valid_loss = 0
    correct = 0.
    accu = 0.
    N = 0  # 正确被分类为载体图像的数目
    P = 0  # 正确被分类为载密图像的数目

    with torch.no_grad():
        for data, target in valid_loader:

            if args.cuda:
                data, target = data.cuda(), target.cuda()
            data, target = Variable(data), Variable(target)
            output = model(data)
            output = F.log_softmax(output, dim=1)
            valid_loss += F.nll_loss(output, target,reduction='sum').item()
            pred = output.max(1, keepdim=True)[1]
            a, b, c = sum(pred, target)
            N += a
            P += b
            correct += c
    valid_loss /= len(valid_loader.dataset)
    accu = float(correct) / len(valid_loader.dataset)
    S = len(valid_loader.dataset)/2  # 待测数据中所有的载密图像个数  具体的数量具体设置，如果载体图像等于载密数量则这样写代码即可
    C = len(valid_loader.dataset)/2  # 待测数据集中所有载体图像的个数
    FPR = (C-N)/C  # 虚警率 即代表载体图像被误判成载密图像 占所有载体图像的比率
    FNR = (S-P)/S  # 漏检率 即代表载密图像被误判成载体图像 占所有载密图像的比率
    # Acc = (P+N)/(C+S)  # 准确率
    # Err = 1-accu  # 错误率
    # print('Valid set 准确率(Acc): {}/{} ({:.6f})'.format(P+N, C+S, accu))
    # print('Valid set 错误率(Err):', Err)
    print('Valid set: Average loss: {:.4f}, Accuracy: {}/{} ({:.6f}%)'.format(valid_loss, correct,len(valid_loader.dataset), 100. * accu))
    print('Valid set 虚警率(FPR): {}/{} ({:.6f})'.format(C - N, C, FPR))  # 假阳率，载体图像误判成栽密图像
    print('Valid set 漏检率(FNR): {}/{} ({:.6f})'.format(S - P, S, FNR))  # 名称定义来自于软件学报论文，假阴率，载密图像误判成载体图像
    writer.add_scalar("valid_loss", valid_loss, epoch)
    writer.add_scalar("valid_accuracy", accu, epoch)
    writer.add_scalar("FPR", FPR, epoch)  # 写反了！！！
    writer.add_scalar("FNR", FNR, epoch)
    return accu, valid_loss


if __name__ == '__main__':
    # time.sleep(23000)
    from time import time
    t1 = time()
    best_acc = 0
    statePath = args.statePath

    if statePath:
        logging.info('-' * 8)
        logging.info('Load state_dict in {}'.format(statePath))
        logging.info('-' * 8)

        all_state = torch.load(statePath)

        original_state = all_state['original_state']
        optimizer_state = all_state['optimizer_state']
        epoch = all_state['epoch']

        model.load_state_dict(original_state)
        optimizer.load_state_dict(optimizer_state)

        startEpoch = epoch + 1

    else:
        startEpoch = 1
    for i in range(startEpoch, args.epochs+1):
        train(i)
        # a =args.log_dir'+str(i)+'.pkl'
        # torch.save(model.state_dict(), a)
        t3 = time()
        valid(i)
        t4 = time()
        print('valid time = ', t4-t3)
        t5 = time()
        test_acc = test(i)
        t6 = time()
        print('test time = ', t6 - t5)
        if test_acc >= best_acc:
            best_acc = test_acc
            location = i
        else:
            best_acc = best_acc
        print('current best_acc:{:.4f},epoch:{}'.format(best_acc, location))
        # t2 = time()
        # print('total_test_time = ', t2 - t1)
        # print('小时数 =', (t2 - t1)/3600)
        # print('Covergence time:', t3-t1)
        print('小时数 =', (t3 - t1) / 3600)

# 执行完毕后恢复标准输出并关闭文件c
sys.stdout = tee.stdout
tee.close()
print('程序的输出已保存到', log_txt)

import time
time.sleep(15)

try:
    send_email(args.title,log_dir,log_txt)
    print("Email has been sent successfully!")
except Exception as e:
    print(f"Failed to send email: {e}")






