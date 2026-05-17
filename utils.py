import sys
import os
import numpy as np
import torch
import random
from torch.utils.data.dataset import Dataset
from PIL import Image
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import cv2
class DatasetPair(Dataset):
    def __init__(self, cover_dir, stego_dir,
                 transform):
        self.cover_dir = cover_dir
        self.stego_dir = stego_dir
        self.cover_list = os.listdir(cover_dir)
        self.transform = transform
        assert len(self.cover_list) != 0, "cover_dir is empty"

    def __len__(self):
        return len(self.cover_list)

    def __getitem__(self, idx):
        idx = int(idx)
        labels = np.array([0,1], dtype='int32')
        cover_path = os.path.join(self.cover_dir,
                                  self.cover_list[idx])
        cover = Image.open(cover_path)
        images = np.empty((2, cover.size[0], cover.size[1], 1),
                          dtype='uint8')
        images[0,:,:,0] = np.array(cover)
        stego_path = os.path.join(self.stego_dir,
                                      self.cover_list[idx])
        stego = Image.open(stego_path)
        images[1,:,:,0] = np.array(stego)
        samples = {'images': images, 'labels': labels}
        if self.transform:
            samples = self.transform(samples)
        return samples

class ToTensor(object):
    def __call__(self, samples):
        images, labels = samples['images'], samples['labels']
        images = (images.transpose((0,3,1,2)).astype('float32') / 255)
        return {'images': torch.from_numpy(images),
                'labels': torch.from_numpy(labels).long()}


class AugData():
    def __call__(self, samples):
        images, labels = samples['images'], samples['labels']

        # Rotation
        rot = random.randint(0, 3)
        images = np.rot90(images, rot, axes=[1, 2]).copy()
        # Mirroring
        if random.random() < 0.5:
            images = np.flip(images, axis=2).copy()

        new_sample = {'images': images, 'labels': labels}

        return new_sample

class Aug():
    def __call__(self, samples):
        images, labels = samples['images'], samples['labels']

        # Rotation
        rot = random.randint(0, 3)
        images = np.rot90(images, rot, axes=[1, 2]).copy()
        # Mirroring
        if random.random() < 0.5:
            images = np.flip(images, axis=2).copy()

        ch = 224     #256
        cw = 224

        h0 = random.randint(0, 32)  # 128
        w0 = random.randint(0, 32)  # 128
        images = images[:, h0:h0 + ch, w0:w0 + cw,:]
        new_sample = {'images': images, 'labels': labels}

        return new_sample





class Tee:
    def __init__(self, filename):
        self.file = open(filename, 'w')
        self.stdout = sys.stdout

    def write(self, message):
        self.stdout.write(message)
        self.file.write(message)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()

def send_email(subject, body, file_path):
    # 邮箱和密码
    from_email = 'linxs_624@126.com'  # 更改为您的发件邮箱
    password = 'JUIBLFXMOIRONYTV'  # 更改为您的邮箱密码
    to_email = '3358001428@qq.com'  # 更改为收件人邮箱

    # 创建 MIME 多部分消息体
    message = MIMEMultipart()
    message['From'] = from_email
    message['To'] = to_email
    message['Subject'] = subject


    # 邮件正文内容
    message.attach(MIMEText(body, 'plain'))

    # # 构造附件
    # with open(file_path, "rb") as attachment:
    #     part = MIMEBase('application', 'octet-stream')
    #     part.set_payload(attachment.read())
    #     encoders.encode_base64(part)
    #     part.add_header('Content-Disposition', "attachment; filename= %s" % file_path.split('/')[-1])
    #     message.attach(part)

    with open(file_path, "r", encoding='utf-8') as file:  # 确保以读取模式打开文本文件
        log_content = file.read()

    # 构造文本附件
    log_attachment = MIMEText(log_content, 'plain')
    log_attachment.add_header('Content-Disposition', 'attachment', filename=file_path.split('/')[-1])
    message.attach(log_attachment)

    # 创建安全连接并发送邮件
    server = smtplib.SMTP_SSL('smtp.126.com', 465)
    server.login(from_email, password)  # 使用授权码登录
    server.sendmail(from_email, to_email, message.as_string())
    server.quit()


