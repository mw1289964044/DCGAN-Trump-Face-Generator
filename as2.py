import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os
import matplotlib.pyplot as plt

# 判别器模型
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),  # (batch_size, 64, 32, 32)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # (batch_size, 128, 16, 16)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),  # (batch_size, 256, 8, 8)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),  # (batch_size, 512, 4, 4)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(512*4*4, 1),  # Output size should be (batch_size, 1)
            nn.Sigmoid()  # Output is between 0 and 1, representing real/fake
        )

    def forward(self, x):
        return self.model(x)

# 生成器模型
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(100, 512, kernel_size=4, stride=1, padding=0),  # (batch_size, 512, 4, 4)
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),  # (batch_size, 256, 8, 8)
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),  # (batch_size, 128, 16, 16)
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # (batch_size, 64, 32, 32)
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),  # (batch_size, 3, 64, 64)
            nn.Tanh()  # Use Tanh to scale the output image to [-1, 1]
        )

    def forward(self, x):
        return self.model(x)

# 初始化模型
z_dim = 100
batch_size = 1024
lr = 0.0002
epochs = 10000
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 网络实例
generator = Generator().to(device)
discriminator = Discriminator().to(device)

# 优化器
optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

# 损失函数
criterion = nn.BCELoss()

# 加载数据集
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # Normalize to [-1, 1]
])

dataset = datasets.ImageFolder(root='./trump', transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 训练循环
# 训练判别器
for epoch in range(epochs):
    for i, (imgs, _) in enumerate(dataloader):
        batch_size = imgs.size(0)  # 获取当前批次的大小
        imgs = imgs.to(device)

        # 动态调整目标标签大小
        real_labels = torch.ones(batch_size, 1).to(device)
        fake_labels = torch.zeros(batch_size, 1).to(device)

        # 训练判别器
        optimizer_d.zero_grad()

        # 真实图像
        output = discriminator(imgs)
        output = output.view(-1, 1)  # 确保输出的大小是 (batch_size, 1)
        err_d_real = criterion(output, real_labels)
        err_d_real.backward()

        # 生成假图像
        z = torch.randn(batch_size, z_dim, 1, 1).to(device)
        fake_imgs = generator(z)
        output = discriminator(fake_imgs.detach())  # 断开生成器与判别器的连接
        output = output.view(-1, 1)  # 确保输出的大小是 (batch_size, 1)
        err_d_fake = criterion(output, fake_labels)
        err_d_fake.backward()

        optimizer_d.step()

        # 训练生成器
        optimizer_g.zero_grad()

        output = discriminator(fake_imgs)
        output = output.view(-1, 1)  # 确保输出的大小是 (batch_size, 1)
        err_g = criterion(output, real_labels)
        err_g.backward()

        optimizer_g.step()

        # 打印进度
        if (epoch % 50 == 0) and (i == len(dataloader) - 1):
            print(f"Epoch [{epoch}/{epochs}], d_loss: {err_d_real.item() + err_d_fake.item()}, g_loss: {err_g.item()}")
            
            # 保存生成的图像
            save_dir = 'generated_images'
            os.makedirs(save_dir, exist_ok=True)
            save_image(fake_imgs.data[:25], os.path.join(save_dir, f"generated_{epoch}.png"), nrow=5, normalize=True)


# 保存最终生成器模型
torch.save(generator.state_dict(), 'generator.pth')

# 生成并展示最终图像
z = torch.randn(1, z_dim, 1, 1).to(device)
fake_img = generator(z)
fake_img = fake_img.squeeze().cpu().detach().numpy().transpose(1, 2, 0)
fake_img = (fake_img + 1) / 2  # 反归一化到 [0, 1]
plt.imshow(fake_img)
plt.show()
