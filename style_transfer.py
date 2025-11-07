import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from PIL import Image
import matplotlib.pyplot as plt

import torchvision.transforms as transforms
from torchvision.models import vgg19, VGG19_Weights

import argparse


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)

# desired size of the output image
imsize = 512 if torch.cuda.is_available() else 256  # use small size if no GPU

# 全局变量，用于记录上一次True时的尺寸
last_size = None

def image_loader(image_name, record_size=False):
    global last_size
    
    image = Image.open(image_name)
    
    if record_size:
        # 记录缩放后的尺寸
        resized_image = transforms.Resize(imsize)(image)
        last_size = resized_image.size[::-1]  # (width, height)
        print(f"Recorded size: {last_size}")
    
    # 使用全局尺寸或默认尺寸进行缩放
    if last_size is not None and not record_size:
        resize_transform = transforms.Resize(last_size)
    else:
        resize_transform = transforms.Resize(imsize)
    
    # 应用缩放和转换
    image = resize_transform(image)
    image = transforms.ToTensor()(image).unsqueeze(0)
    
    return image.to(device, torch.float)


unloader = transforms.ToPILImage()  # reconvert into PIL image


def imsave(tensor, path):
    image = tensor.cpu().clone()  # we clone the tensor to not do changes on it
    image = image.squeeze(0)      # remove the fake batch dimension
    image = unloader(image)
    image.save(f'{path}.jpg')
    

class ContentLoss(nn.Module):

    def __init__(self, target,):
        super(ContentLoss, self).__init__()
        # we 'detach' the target content from the tree used
        # to dynamically compute the gradient: this is a stated value,
        # not a variable. Otherwise the forward method of the criterion
        # will throw an error.
        self.target = target.detach()

    def forward(self, input):
        self.loss = F.mse_loss(input, self.target)
        return input
    

def gram_matrix(input):
    a, b, c, d = input.size()  # a=batch size(=1)
    # b=number of feature maps
    # (c,d)=dimensions of a f. map (N=c*d)

    features = input.view(a * b, c * d)  # resize F_XL into \hat F_XL

    G = torch.mm(features, features.t())  # compute the gram product

    # we 'normalize' the values of the gram matrix
    # by dividing by the number of element in each feature maps.
    return G.div(a * b * c * d)


class StyleLoss(nn.Module):

    def __init__(self, target_feature):
        super(StyleLoss, self).__init__()
        self.target = gram_matrix(target_feature).detach()

    def forward(self, input):
        G = gram_matrix(input)
        self.loss = F.mse_loss(G, self.target)
        return input
    

cnn = vgg19(weights=VGG19_Weights.DEFAULT).features.eval()

cnn_normalization_mean = torch.tensor([0.485, 0.456, 0.406])
cnn_normalization_std = torch.tensor([0.229, 0.224, 0.225])

# create a module to normalize input image so we can easily put it in a
# ``nn.Sequential``
class Normalization(nn.Module):
    def __init__(self, mean, std):
        super(Normalization, self).__init__()
        # .view the mean and std to make them [C x 1 x 1] so that they can
        # directly work with image Tensor of shape [B x C x H x W].
        # B is batch size. C is number of channels. H is height and W is width.
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def forward(self, img):
        # normalize ``img``
        return (img - self.mean) / self.std
    

# desired depth layers to compute style/content losses :
content_layers_default = []
style_layers_default = []


def parse_layers_format(fmt:str):
    global content_layers_default, style_layers_default

    lst_type = None
    num = 0

    for ch in fmt+'c':
        if ch in {'c', 's'}:
            assert num == 0 or lst_type is not None, 'layers格式错误'
            if lst_type == 'c':
                content_layers_default.append(f'conv_{num}')
            elif lst_type == 's':
                style_layers_default.append(f'conv_{num}')

            lst_type, num = ch, 0
        elif ch.isdigit():
            num = num * 10 + int(ch)


def get_style_model_and_losses(cnn, normalization_mean, normalization_std,
                               style_img, content_img,
                               content_layers=content_layers_default,
                               style_layers=style_layers_default):
    # normalization module
    normalization = Normalization(normalization_mean, normalization_std)

    # just in order to have an iterable access to or list of content/style
    # losses
    content_losses = []
    style_losses = []

    # assuming that ``cnn`` is a ``nn.Sequential``, so we make a new ``nn.Sequential``
    # to put in modules that are supposed to be activated sequentially
    model = nn.Sequential(normalization)

    i = 0  # increment every time we see a conv
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = 'conv_{}'.format(i)
        elif isinstance(layer, nn.ReLU):
            name = 'relu_{}'.format(i)
            # The in-place version doesn't play very nicely with the ``ContentLoss``
            # and ``StyleLoss`` we insert below. So we replace with out-of-place
            # ones here.
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = 'pool_{}'.format(i)
        elif isinstance(layer, nn.BatchNorm2d):
            name = 'bn_{}'.format(i)
        else:
            raise RuntimeError('Unrecognized layer: {}'.format(layer.__class__.__name__))

        model.add_module(name, layer)

        if name in content_layers:
            # add content loss:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module("content_loss_{}".format(i), content_loss)
            content_losses.append(content_loss)

        if name in style_layers:
            # add style loss:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module("style_loss_{}".format(i), style_loss)
            style_losses.append(style_loss)

    # now we trim off the layers after the last content and style losses
    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], ContentLoss) or isinstance(model[i], StyleLoss):
            break

    model = model[:(i + 1)]

    return model, style_losses, content_losses


def get_input_optimizer(input_img):
    # this line to show that input is a parameter that requires a gradient
    optimizer = optim.LBFGS([input_img])
    return optimizer


def run_style_transfer(cnn, normalization_mean, normalization_std,
                       content_img, style_img, input_img, num_steps=50,
                       style_weight=1000000, content_weight=1):
    """Run the style transfer."""
    print('Building the style transfer model..')
    model, style_losses, content_losses = get_style_model_and_losses(cnn,
        normalization_mean, normalization_std, style_img, content_img)

    # We want to optimize the input and not the model parameters so we
    # update all the requires_grad fields accordingly
    input_img.requires_grad_(True)
    # We also put the model in evaluation mode, so that specific layers
    # such as dropout or batch normalization layers behave correctly.
    model.eval()
    model.requires_grad_(False)

    optimizer = get_input_optimizer(input_img)

    print('Optimizing..')
    run = [0]
    while run[0] <= num_steps:

        def closure():
            # correct the values of updated input image
            with torch.no_grad():
                input_img.clamp_(0, 1)

            optimizer.zero_grad()
            model(input_img)
            style_score = 0
            content_score = 0

            for sl in style_losses:
                style_score += sl.loss
            for cl in content_losses:
                content_score += cl.loss

            style_score *= style_weight
            content_score *= content_weight

            loss = style_score + content_score
            loss.backward()

            run[0] += 1
            if run[0] % 10 == 0:
                print("run {}:".format(run))
                print('Style Loss : {:4f} Content Loss: {:4f}'.format(
                    style_score.item(), content_score.item()))
                print()

            return style_score + content_score

        optimizer.step(closure)

    # a last correction...
    with torch.no_grad():
        input_img.clamp_(0, 1)

    return input_img


def main():
    # parser
    parser = argparse.ArgumentParser(description='这是一个风格迁移程序')
    
    parser.add_argument('content_path', help='内容图像路径')
    parser.add_argument('style_path', help='风格图像路径')
    parser.add_argument('-o', '--output-path', help='输出文件路径', default='auto')
    parser.add_argument('-s', '--num-steps', type=int, help='迭代次数', default=50)
    parser.add_argument('-l', '--layers', help='损失层次', default='c4s1s2s3s4s5')
    
    args = parser.parse_args()
    content_path = args.content_path
    style_path = args.style_path
    output_path = args.output_path
    num_steps = args.num_steps

    def get_name(path:str):
        return path.split('.')[0].split('/')[-1]

    if output_path == 'auto':
        output_path = f'style_transfer_results/{get_name(content_path)}_styled_by_{get_name(style_path)}'

    parse_layers_format(args.layers)

    print(f'{content_layers_default=}\n{style_layers_default=}')

    # load data
    content_img = image_loader(content_path, record_size=True)
    style_img = image_loader(style_path)

    # print(content_img.size(), style_img.size())

    assert content_img.size() == style_img.size(), \
        "error in resize of input image"
    
    input_img = content_img.clone()

    # optimize
    output = run_style_transfer(
        cnn,
        cnn_normalization_mean,
        cnn_normalization_std,
        content_img,
        style_img,
        input_img,
        num_steps=num_steps
    )
    
    # output
    imsave(output, output_path)
    

if __name__ == '__main__':
    main()