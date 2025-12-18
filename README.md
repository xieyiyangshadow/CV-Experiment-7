# 使用ResNet网络对cifar10数据集进行图像分类

## 实验目的

通过使用 PyTorch 实现 ResNet 网络。
## 实验内容

### 导入依赖库
导入 PyTorch 核心库、图像处理库 torchvision、数据加载器、数值计算库 numpy/pandas 以及绘图库 matplotlib。
```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import matplotlib.pyplot as plt
from tqdm import tqdm
```

### 定义超参数和数据集
定义批次大小、训练轮数、学习率和早停耐心值。加载 CIFAR-10 数据集，并将其转换为 Tensor 格式。CIFAR-10 包含 10 个类别的 60000 张 32x32 彩色图像。
```python
BATCH_SIZE = 64
EPOCHS = 100
LR = 0.001
EARLY_STOPPING_PATIENCE = 10

cifar10_train = torchvision.datasets.CIFAR10(
    root='./data', train=True, transform=transforms.ToTensor(), download=True)
cifar10_test = torchvision.datasets.CIFAR10(
    root='./data', train=False, transform=transforms.ToTensor(), download=True)
train_loader = DataLoader(cifar10_train, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(cifar10_test, batch_size=BATCH_SIZE, shuffle=False)
```

### 定义网络结构
定义残差学习块 `Residential_learning_block` 和主网络 `ResNet`。

首先定义了残差块，这里参考了ResNet18的残差块结构，首先是一个3\*3的卷积层，通过relu激活函数再接一个3\*3的的卷积层，最后将最开始的x与得到的结果相加，通过relu激活函数后返回。为了防止当第一个卷积层stride为2时，图像的尺寸会减半，从而导致最开始的x和最后输出的out尺寸不一致无法相加，所以使用downsample即下采样层来使得尺寸一致，从而实现残差网络的残差块结构。

定义的ResNet网络包含初始的 7x7 卷积和最大池化，随后堆叠多个残差块（layer1 到 layer7），这一步可以直接调用之前定义的残差块网络类来实现，最后通过全局平均池化和全连接层输出分类结果。
```python
class Residential_learning_block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Residential_learning_block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.downsample = None
        # 如果步长不为1或者输入输出通道不一致，需要定义一个下采样层来调整 x 的尺寸
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        indentity = x
        if self.downsample is not None:
            indentity = self.downsample(x)
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.relu(out + indentity)
        return out

class ResNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = Residential_learning_block(64, 64) #第一个和第二个残差块
        self.layer2 = Residential_learning_block(64, 128, stride=2) #第三个残差块，stride=2
        self.layer3 = Residential_learning_block(128, 128) #第四个残差块
        self.layer4 = Residential_learning_block(128, 256, stride=2) #第五个残差块，stride=2
        self.layer5 = Residential_learning_block(256, 256) #第六个残差块
        self.layer6 = Residential_learning_block(256, 512, stride=2) #第七个残差块，stride=2
        self.layer7 = Residential_learning_block(512, 512) #第八个残
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        out = self.conv1(x)
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)  
        out = self.layer5(out)
        out = self.layer6(out)
        out = self.layer7(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out
```

### 实例化模型并训练
实例化 ResNet 模型并移动到GPU来加速训练。定义交叉熵损失函数、Adam 优化器和 StepLR 学习率调度器。

训练循环中包含训练阶段和验证阶段。记录每个 epoch 的损失和准确率。实现了早停机制，如果验证集损失在设定的早停轮数内没有下降，则停止训练。保存验证集损失最低的最佳模型。
```python
num_classes = train_loader.dataset.classes.__len__()
model = ResNet(in_channels=3, num_classes=num_classes)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

with tqdm(total=EPOCHS, desc="Training Progress") as pbar:
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        train_loss = running_loss / total
        train_accuracy = 100. * correct / total
        tain_losses.append(train_loss)
        train_accuracies.append(train_accuracy)

        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_running_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        val_loss = val_running_loss / val_total
        val_accuracy = 100. * val_correct / val_total
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        scheduler.step(val_losses[-1])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_epoch = epoch
            torch.save(model.state_dict(), 'best_resnet_model.pth')

        if epoch - best_val_epoch >= EARLY_STOPPING_PATIENCE:
            print(f'Early stopping at epoch {epoch}')
            break

        pbar.set_postfix({'Train Loss': f'{train_loss:.4f}', 'Val Loss': f'{val_loss:.4f}',
                          'Train Acc': f'{train_accuracy:.2f}%', 'Val Acc': f'{val_accuracy:.2f}%'})
        pbar.update(1)
```

### 可视化结果
绘制训练集和验证集的损失曲线及准确率曲线，直观展示训练过程。
```python
plt.figure(figsize=(8, 8))
plt.subplot(2, 2, 1)
plt.plot(tain_losses, label='Train Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.subplot(2, 2, 2)
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Validation Loss')
plt.subplot(2, 2, 3)
plt.plot(train_accuracies, label='Train Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.title('Training Accuracy')
plt.subplot(2, 2, 4)
plt.plot(val_accuracies, label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.title('Validation Accuracy')
plt.tight_layout()
plt.show()
```
> ![](images/curve.png)

可以从图中看到，训练集的损失随着epoch的增加平稳下降但是验证集损失震荡明显，说明模型出现了严重过拟合现象，可能可以通过对模型进行预处理得到改善

加载最佳模型，在测试集上进行预测，生成混淆矩阵，以评估模型在各个类别上的表现。
```python
from sklearn.metrics import classification_report, confusion_matrix
model.load_state_dict(torch.load('best_resnet_model.pth'))
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
plt.figure(figsize=(10, 8))
cm = confusion_matrix(all_labels, all_preds)
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(len(cifar10_test.classes))
plt.xticks(tick_marks, cifar10_test.classes, rotation=45)
plt.yticks(tick_marks, cifar10_test.classes)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.show()
```
> ![](images/confusion.png)

混淆矩阵中可以看出，在对角线上即预测准确的颜色较深，说明模型对这些特征能够进行不错的提取效果，但在一些类别上出现了明显的误判现象。

于是我对训练集数据进行了预处理如下

```python
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor()
])
```

首先对数据集图像进行了随机翻转，加入了随机裁切，使得模型不仅仅只是对数据图像进行死记硬背而是学习到其特征，可以从预处理后的数据进行训练时的曲线看出

> ![](images/curve_p.png)

训练时的损失和准确率都随着epoch的增加平滑下降和上升，且验证集表现出来的虽然也有震荡，但相较于没有进行预处理时的数据训练，有了明显的优化趋势，最后的10个epoch由于触发了早停机制，所以最终模型实际上是倒数第十个epoch所保存的模型。

> ![](images/confusion_p.png)

根据新的混淆矩阵也可以看出，模型在测试集上的表现明显优于之前没有预处理的训练结果，在之前没有很好判断的类别上也实现了进步，得到了良好的判断准确率。

## 实验结果分析
- 训练过程中，随着 Epoch 增加，训练损失和验证损失总体呈下降趋势，准确率逐渐上升，说明模型有效地学习了 CIFAR-10 数据集的特征。
- 通过引入残差结构，网络能够构建得更深而不容易出现梯度消失或退化问题。
- 使用了学习率衰减（StepLR）和早停策略，有助于模型在训练时自行调节。
- 通过混淆矩阵可以观察到模型在不同类别上的表现差异，但是在某些外观相似的类别可能存在较高的误判率。
- 在经过了预处理后，在各个方面都有了显著的改善。

## 实验小结
本次实验使用 PyTorch 实现了基于 ResNet 的图像分类模型，并在 CIFAR-10 数据集上进行了训练。通过自定义残差块，解决了深层网络训练困难的问题。实验中实现了数据预处理、模型定义、训练循环、验证评估、早停机制以及结果可视化等功能。最终通过混淆矩阵验证了模型的有效性