import torch
import torch.nn as nn
from torchvision import transforms
from trex_utils import resolve_model_name
import os

# Normalize layer (currently a no-op passthrough)
class Normalize(nn.Module):
    """Optional input normalization module (disabled passthrough by default).

    Present to allow easy re-enabling of standard imagenet normalization; the
    current pipeline feeds raw inputs without normalization.
    """
    def __init__(self, device, channels):
        super(Normalize, self).__init__()
        self.norm = None
        self.device = device
        self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406][:channels], std=[0.229, 0.224, 0.225][:channels])
        
    def forward(self, x):
        #if self.norm is None:
        #    channels = x.size(1)
        #    self.norm = transforms.Normalize(mean=[0.485, 0.456, 0.406][:channels], std=[0.229, 0.224, 0.225][:channels])
        #print(f'x: {x.size()} output shape: {self.norm.output_shape}')
        return x  # passthrough; normalization disabled
        #return (x / 127.5) - 1.0
        #return x

class ImageNetCropNormalize(nn.Module):
    """ImageNet channel statistics stored with the trained recognition weights."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))

    def forward(self, x):
        # Broadcasting replicates grayscale crops across the three pretrained channels.
        return (x / 255. - self.mean) / self.std


def _batch_norm(layer, x):
    # With one value per channel there is no sample variance. The crop still
    # contributes gradients to both the affine parameters and the classifier.
    if layer.training and x.numel() == x.shape[1] and isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
        return nn.functional.batch_norm(x, layer.running_mean, layer.running_var,
                                        layer.weight, layer.bias, training=False, eps=layer.eps)
    return layer(x)


class SingletonSafeBatchNorm2d(nn.BatchNorm2d):
    def forward(self, x):
        # A single value per channel can train the affine parameters, but
        # cannot provide a variance estimate for the running statistics.
        if self.training and self.track_running_stats and x.numel() == x.shape[1]:
            return nn.functional.batch_norm(x, self.running_mean, self.running_var,
                                            self.weight, self.bias, training=False, eps=self.eps)
        return super().forward(x)


def _contiguous_mps_batchnorm_input(layer, args):
    if layer.training and args[0].device.type == "mps":
        return (args[0].contiguous(),)


# %%
# Define v200 model
class V200(nn.Module):
    """Custom CNN (V200) expecting NCHW inputs; head outputs class logits.

    Typically wrapped by PermuteAxesWrapper so external callers can pass NHWC.
    """
    def __init__(self, image_width, image_height, num_classes, channels):
        super(V200, self).__init__()
        self.conv1 = nn.Conv2d(channels, 64, kernel_size=3, padding='same')
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding='same')
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=3)
        self.dropout1 = nn.Dropout2d(0.05)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding='same')
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU()

        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, padding='same')
        self.bn4 = nn.BatchNorm2d(512)
        self.relu4 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=3)
        self.dropout2 = nn.Dropout2d(0.25)

        self.conv5 = nn.Conv2d(512, 512, kernel_size=3, padding='same')
        self.bn5 = nn.BatchNorm2d(512)
        self.relu5 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=3)
        self.dropout3 = nn.Dropout2d(0.05)

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(512, 1024)
        self.bn6 = nn.BatchNorm1d(1024)
        self.relu6 = nn.ReLU()
        self.dropout4 = nn.Dropout(0.05)

        self.fc2 = nn.Linear(1024, num_classes)
        
    def forward(self, x):
        if x.dim() == 4:
            try:
                x = x.contiguous(memory_format=torch.channels_last)
            except Exception:
                x = x.contiguous()
        #from torch.mps import profiler

        #with profiler.profile() as prof:
        if True:
            x = self.relu1(self.bn1(self.conv1(x)))
            x = self.pool1(self.relu2(self.bn2(self.conv2(x))))
            x = self.dropout1(x)

            x = self.relu3(self.bn3(self.conv3(x)))
            x = self.pool2(self.relu4(self.bn4(self.conv4(x))))
            x = self.dropout2(x)

            x = self.relu5(self.bn5(self.conv5(x)))
            x = self.pool3(x)
            x = self.dropout3(x)

            x = self.global_avg_pool(x)
            # Use reshape to handle potential non-contiguous inputs safely
            x = x.reshape(x.size(0), -1)  # Flatten

            x = self.relu6(_batch_norm(self.bn6, self.fc1(x)))
            x = self.dropout4(x)
            x = self.fc2(x)
        
        return x

# %%
# Define v119 model
class V119(nn.Module):
    """Custom CNN (V119) expecting NCHW inputs; head outputs class logits.

    Typically wrapped by PermuteAxesWrapper so external callers can pass NHWC.
    """
    def __init__(self, image_width, image_height, num_classes, channels):
        super(V119, self).__init__()
        self.conv1 = nn.Conv2d(channels, 256, kernel_size=5, padding='same')
        self.bn1 = nn.BatchNorm2d(256)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.dropout1 = nn.Dropout2d(0.05)

        self.conv2 = nn.Conv2d(256, 128, kernel_size=5, padding='same')
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        self.dropout2 = nn.Dropout2d(0.05)

        self.conv3 = nn.Conv2d(128, 32, kernel_size=5, padding='same')
        self.bn3 = nn.BatchNorm2d(32)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2)
        self.dropout3 = nn.Dropout2d(0.05)

        self.conv4 = nn.Conv2d(32, 128, kernel_size=5, padding='same')
        self.bn4 = nn.BatchNorm2d(128)
        self.relu4 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(kernel_size=2)
        self.dropout4 = nn.Dropout2d(0.05)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * (image_width // 16) * (image_height // 16), 1024)
        self.bn5 = nn.BatchNorm1d(1024)
        self.relu5 = nn.ReLU()
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        if x.dim() == 4:
            try:
                x = x.contiguous(memory_format=torch.channels_last)
            except Exception:
                x = x.contiguous()
        # Input is NCHW; NHWC->NCHW permutation happens in PermuteAxesWrapper
        #x = x.permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        x = self.dropout3(x)

        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        x = self.pool4(x)
        x = self.dropout4(x)

        x = self.flatten(x)
        x = self.fc1(x)
        x = _batch_norm(self.bn5, x)
        x = self.relu5(x)
        x = self.fc2(x)
        return x

# %%
# Define v118_3 model
class V118_3(nn.Module):
    """Compact CNN (V118_3) expecting NCHW inputs; head outputs class logits.

    Typically wrapped by PermuteAxesWrapper so external callers can pass NHWC.
    """
    def __init__(self, image_width, image_height, num_classes, channels):
        super(V118_3, self).__init__()
        self.conv1 = nn.Conv2d(channels, 16, kernel_size=5, padding='same')
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.dropout1 = nn.Dropout2d(0.05)

        self.conv2 = nn.Conv2d(16, 64, kernel_size=5, padding='same')
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        self.dropout2 = nn.Dropout2d(0.05)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=5, padding='same')
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2)
        self.dropout3 = nn.Dropout2d(0.05)

        # self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * (image_width // 8) * (image_height // 8), 100)
        self.bn4 = nn.LayerNorm(100)
        self.relu4 = nn.ReLU()
        self.dropout4 = nn.Dropout(0.05)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        # Keep channels-last contiguous to minimize layout flips
        if x.dim() == 4:
            x = x.contiguous(memory_format=torch.channels_last)

        # Block 1
        #print("CF1:", x.is_contiguous(), "CL:", x.is_contiguous(memory_format=torch.channels_last), "stride:", x.stride())
        x = self.conv1(x)
        #print("CF2:", x.is_contiguous(), "CL:", x.is_contiguous(memory_format=torch.channels_last), "stride:", x.stride())
        x = self.bn1(x.contiguous())  # keep channels_last; conv output is already contiguous
        #print("CF3:", x.is_contiguous(), "CL:", x.is_contiguous(memory_format=torch.channels_last), "stride:", x.stride())
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        # Block 2
        x = self.conv2(x)
        #print("CF4:", x.is_contiguous(), "CL:", x.is_contiguous(memory_format=torch.channels_last), "stride:", x.stride())
        x = self.bn2(x)
        #print("CF5:", x.is_contiguous(), "CL:", x.is_contiguous(memory_format=torch.channels_last), "stride:", x.stride())
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        # Block 3
        x = self.conv3(x)
        #print("CF6:", x.is_contiguous(), "CL:", x.is_contiguous(memory_format=torch.channels_last), "stride:", x.stride())
        x = self.bn3(x)
        #print("CF7:", x.is_contiguous(), "CL:", x.is_contiguous(memory_format=torch.channels_last), "stride:", x.stride())
        x = self.relu3(x)
        x = self.pool3(x)
        x = self.dropout3(x)

        # Flatten safely (no view())
        x = x.reshape(x.size(0), -1)

        # Head
        x = self.fc1(x)
        x = self.bn4(x.contiguous())
        x = self.relu4(x)
        x = self.dropout4(x)
        x = self.fc2(x)
        return x

# %%
# Define v110 model
class V110(nn.Module):
    """Shallow CNN (V110) expecting NCHW inputs; head outputs class logits.

    Typically wrapped by PermuteAxesWrapper so external callers can pass NHWC.
    """
    def __init__(self, image_width, image_height, num_classes, channels):
        super(V110, self).__init__()
        self.conv1 = nn.Conv2d(channels, 16, kernel_size=5, padding='same')
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout2d(0.25)

        self.conv2 = nn.Conv2d(16, 64, kernel_size=5, padding='same')
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout2d(0.25)

        self.conv3 = nn.Conv2d(64, 100, kernel_size=5, padding='same')
        self.pool3 = nn.MaxPool2d(kernel_size=2)
        self.bn3 = nn.BatchNorm2d(100)
        self.relu3 = nn.ReLU()
        self.dropout3 = nn.Dropout2d(0.25)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(100 * (image_width // 8) * (image_height // 8), 100)
        self.bn4 = nn.BatchNorm1d(100)
        self.relu4 = nn.ReLU()
        self.dropout4 = nn.Dropout(0.25)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        if x.dim() == 4:
            try:
                x = x.contiguous(memory_format=torch.channels_last)
            except Exception:
                x = x.contiguous()
        x = self.conv1(x)
        x = self.pool1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.conv2(x)
        x = self.pool2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        x = self.conv3(x)
        x = self.pool3(x)
        x = _batch_norm(self.bn3, x)
        x = self.relu3(x)
        x = self.dropout3(x)

        x = self.flatten(x)
        x = self.fc1(x)
        x = _batch_norm(self.bn4, x)
        x = self.relu4(x)
        x = self.dropout4(x)
        x = self.fc2(x)
        return x

# %%
# Define v100 model
class V100(nn.Module):
    """Baseline CNN (V100) expecting NCHW inputs; head outputs class logits.

    Typically wrapped by PermuteAxesWrapper so external callers can pass NHWC.
    """
    def __init__(self, image_width, image_height, num_classes, channels):
        super(V100, self).__init__()
        self.conv1 = nn.Conv2d(channels, 16, kernel_size=5, padding='same')
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.dropout1 = nn.Dropout2d(0.25)

        self.conv2 = nn.Conv2d(16, 64, kernel_size=5, padding='same')
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2)
        self.dropout2 = nn.Dropout2d(0.25)

        self.conv3 = nn.Conv2d(64, 100, kernel_size=5, padding='same')
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2)
        self.dropout3 = nn.Dropout2d(0.25)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(100 * (image_width // 8) * (image_height // 8), 100)
        self.relu4 = nn.ReLU()
        self.dropout4 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        if x.dim() == 4:
            try:
                x = x.contiguous(memory_format=torch.channels_last)
            except Exception:
                x = x.contiguous()
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        x = self.conv3(x)
        x = self.relu3(x)
        x = self.pool3(x)
        x = self.dropout3(x)

        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu4(x)
        x = self.dropout4(x)
        x = self.fc2(x)
        return x

# %%
import torch
import torch.nn as nn
import torchvision.models as models

class ViTS8DINO(nn.Module):
    """Fine-tune the first six DINO ViT-S/8 blocks on native-resolution NHWC crops."""

    def __init__(self, num_classes, channels, image_width, image_height, *, pretrained):
        super().__init__()
        # timm imports HRNet's @torch.jit.interface even when constructing a ViT.
        restore_interface = not hasattr(torch.jit, "interface") and hasattr(getattr(torch.jit, "_script", None), "interface")
        if restore_interface:
            torch.jit.interface = torch.jit._script.interface
        try:
            import timm
        except ModuleNotFoundError as error:
            if error.name != "timm":
                raise
            raise RuntimeError(
                "vit_s8_dino requires timm. To train without timm, select v118_3 "
                "and start a new training run."
            ) from error
        finally:
            if restore_interface:
                del torch.jit.interface
        from timm.layers import resample_abs_pos_embed

        if channels not in (1, 3):
            raise ValueError(f"vit_s8_dino expects grayscale or RGB crops, got {channels} channels")
        padded_size = tuple((size + 7) // 8 * 8 for size in (image_height, image_width))
        self.encoder = timm.create_model("vit_small_patch8_224.dino", pretrained=False,
                                         img_size=padded_size, num_classes=0)
        if pretrained:
            import hashlib
            from pathlib import Path

            filename = "dino_deitsmall8_pretrain.pth"
            url = f"https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_pretrain/{filename}"
            sha256 = "55c8b267f479b614ec20858947ce361ba804846c193e20be74263a096bb6d75e"
            path = Path(torch.hub.get_dir()) / "checkpoints" / filename
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.hub.download_url_to_file(url, str(path), hash_prefix=sha256)
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                if digest.hexdigest() != sha256:
                    raise ValueError(f"DINO checkpoint checksum mismatch: {path}")
                stream.seek(0)
                state = torch.load(stream, map_location="cpu", weights_only=True)
            state["pos_embed"] = resample_abs_pos_embed(state["pos_embed"], self.encoder.patch_embed.grid_size)
            self.encoder.load_state_dict(state, strict=True)
        self.encoder.blocks = self.encoder.blocks[:6]
        self.head = nn.Linear(self.encoder.num_features, num_classes)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, crops):
        x = crops.permute(0, 3, 1, 2).expand(-1, 3, -1, -1) / 255.
        x = (x - self.mean) / self.std
        height, width = x.shape[-2:]
        x = nn.functional.pad(x, (0, -width % 8, 0, -height % 8))
        return self.head(self.encoder(x))


class ModelFetcher:
    """Factory/registry for official and custom backbones, wrapped for NHWC input.

    - Official torchvision models have their first conv adapted to input channels.
    - Returned models accept NHWC crops on the requested device. CNNs use
      PermuteAxesWrapper for the NHWC -> NCHW conversion.
    """
    def __init__(self):
        self.versions = {}
        self.add_official_models()
        self.add_custom_models()

    def add_official_models(self):
        def top_for(model, num_classes, resize=None):
            for name, layer in list(model.named_modules()):
                if isinstance(layer, nn.BatchNorm2d):
                    norm = SingletonSafeBatchNorm2d(layer.num_features, eps=layer.eps, momentum=layer.momentum,
                                                    affine=layer.affine, track_running_stats=layer.track_running_stats)
                    norm.load_state_dict(layer.state_dict())
                    norm.train(layer.training)
                    parent, _, child = name.rpartition(".")
                    setattr(model.get_submodule(parent), child, norm)

            # Fine-tune the complete pretrained backbone.
            for param in model.parameters():
                param.requires_grad = True

            # Modify the final fully connected layer to match num_classes
            if hasattr(model, 'fc'):
                print(f"model.fc: {model.fc}")
                num_features = model.fc.in_features
                model.fc = nn.Linear(num_features, num_classes)
                #model.fc = nn.Sequential(
                #    nn.Flatten(),
                #    nn.Linear(num_features, num_classes),
                #    nn.Softmax(dim=1)
                #)
            elif hasattr(model, 'classifier'):
                print(model.classifier)
                for i in range(len(model.classifier)):
                    j = len(model.classifier) - i - 1

                    if isinstance(model.classifier[j], nn.Linear):
                        num_features = model.classifier[j].in_features
                        print(f"num_features: {num_features}")
                        print(f"classifier: {model.classifier[j]}")
                        model.classifier[j] = nn.Linear(num_features, num_classes)
                        break

            if resize is not None:
                model = nn.Sequential(
                    nn.Upsample(size=resize, mode='bilinear'),
                    model
                )
            return model

        def modify_first_layer(model, channels):
            if channels != 3:
                if hasattr(model, 'features'):
                    if hasattr(model.features, '0'):
                        print(f"model.features[0]: {model.features[0]}")
                        if type(model.features[0]) == nn.Conv2d:
                            if hasattr(model, 'avgpool'):
                                print(f"model.avgpool: {model.avgpool}")
                                print(f"model.features[-1]: {model.features[-3]}")
                                print(f"model.classifier[0]: {model.classifier[0]}")
                                #model.avgpool = nn.Sequential(
                                #    nn.AdaptiveAvgPool2d((1, 1)),
                                #    nn.Linear(model.features[-3].out_channels, model.classifier[0].in_features),
                                #)
                                #model.avgpool = nn.AdaptiveAvgPool2d((196, 32))

                            model.features[0] = nn.Conv2d(channels, model.features[0].out_channels, kernel_size=model.features[0].kernel_size, stride=model.features[0].stride, padding=model.features[0].padding, bias=False)
                        else:
                            model.features[0][0] = nn.Conv2d(channels, model.features[0][0].out_channels, kernel_size=model.features[0][0].kernel_size, stride=model.features[0][0].stride, padding=model.features[0][0].padding, bias=False)
                elif hasattr(model, 'conv1'):
                    model.conv1 = nn.Conv2d(channels, model.conv1.out_channels, kernel_size=model.conv1.kernel_size, stride=model.conv1.stride, padding=model.conv1.padding, bias=False)
                elif hasattr(model, 'Conv2d_1a_3x3'):
                    print(f"model.Conv2d_1a_3x3: {model.Conv2d_1a_3x3}")
                    model.Conv2d_1a_3x3.conv = nn.Conv2d(
                        channels, 
                        model.Conv2d_1a_3x3.conv.out_channels, 
                        kernel_size=model.Conv2d_1a_3x3.conv.kernel_size, 
                        stride=model.Conv2d_1a_3x3.conv.stride, 
                        padding=model.Conv2d_1a_3x3.conv.padding, 
                        bias=False)
            return model

        # These backbones consume ImageNet-normalized RGB, including replicated grayscale.
        pretrained_backbones = {
            "convnext_base": (models.convnext_base, models.ConvNeXt_Base_Weights.DEFAULT),
            "vgg_16": (models.vgg16, models.VGG16_Weights.DEFAULT),
            "vgg_19": (models.vgg19, models.VGG19_Weights.DEFAULT),
            "mobilenet_v3_small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
            "resnet_50_v2": (models.resnet50, models.ResNet50_Weights.DEFAULT),
            "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
            "resnet_18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
        }

        self.pretrained_backbones = set(pretrained_backbones)

        def pretrained_factory(builder, weights):
            def create(num_classes, channels, *, pretrained=True):
                return top_for(builder(weights=weights if pretrained else None), num_classes)
            return create

        for name, (builder, weights) in pretrained_backbones.items():
            self.versions[name] = pretrained_factory(builder, weights)

        def inception_v3(num_classes, channels):
            model = models.inception_v3(#weights=models.Inception_V3_Weights.DEFAULT, 
                                        num_classes=num_classes, aux_logits=False)
            model = modify_first_layer(model, channels)
            return top_for(model, num_classes, resize=(299,299))

        self.versions["inception_v3"] = inception_v3

        def mobilenet_v3_large(num_classes, channels):
            model = models.mobilenet_v3_large(
                #weights=models.MobileNet_V3_Large_Weights.DEFAULT
            )
            model = modify_first_layer(model, channels)
            return top_for(model, num_classes)

        self.versions["mobilenet_v3_large"] = mobilenet_v3_large

        self.array_of_all_official_models = [
            "convnext_base", "vgg_16", "vgg_19", "mobilenet_v3_small", "mobilenet_v3_large", 
            "resnet_50_v2", "efficientnet_b0", "inception_v3", "resnet_18"
        ]

    def add_custom_models(self):
        self.versions["vit_s8_dino"] = ViTS8DINO

        def v200(num_classes, channels, image_width, image_height):
            return V200(image_width=image_width, image_height=image_height, num_classes=num_classes, channels=channels)
        
        self.versions["v200"] = v200

        def v119(num_classes, channels, image_width, image_height):
            return V119(image_width=image_width, image_height=image_height, num_classes=num_classes, channels=channels)

        self.versions["v119"] = v119

        def v118_3(num_classes, channels, image_width, image_height):
            return V118_3(image_width=image_width, image_height=image_height, num_classes=num_classes, channels=channels)

        self.versions["v118_3"] = v118_3

        def v100(num_classes, channels, image_width, image_height):
            return V100(image_width=image_width, image_height=image_height, num_classes=num_classes, channels=channels)

        self.versions["v100"] = v100

        def v110(num_classes, channels, image_width, image_height):
            return V110(image_width=image_width, image_height=image_height, num_classes=num_classes, channels=channels)

        self.versions["v110"] = v110

        self.array_of_custom_models = [
            "v119", "v118_3", "v100", "v110", "vit_s8_dino"
        ]

    def get_model(self, model_name, num_classes, channels, image_width=None, image_height=None, device=None,
                  *, initialize_dino=True, for_checkpoint=False):
        """Return a configured model by name, moved to `device` and accepting NHWC.

        Custom models use `image_width`/`image_height`; official models ignore them.
        """
        model_name = self.resolve_name(model_name)
        if model_name == "vit_s8_dino":
            return self.versions[model_name](num_classes, channels, image_width, image_height,
                                             pretrained=initialize_dino and not for_checkpoint).to(device)
        if model_name in self.versions:
            if model_name in self.pretrained_backbones:
                model = self.versions[model_name](num_classes, channels, pretrained=not for_checkpoint)
            elif model_name in self.array_of_all_official_models:
                model = self.versions[model_name](num_classes, channels)
            else:
                model = self.versions[model_name](num_classes, channels, image_width, image_height)
            
            # ResNet convolution backward on MPS can reject channels-last
            # weights when a single crop reaches a 1 x 1 feature map.
            if str(device).startswith('mps') and model_name not in ("resnet_18", "resnet_50_v2"):
                model = model.to(device, memory_format=torch.channels_last)
            else:
                model = model.to(device)
            wrapper = PermuteAxesWrapper(channels, model, device=device)
            if model_name in self.pretrained_backbones:
                wrapper.normalize = ImageNetCropNormalize().to(device)
            # Optional: compile for speed. On MPS, skip Inductor to avoid stride-guard issues.
            '''try:
                if hasattr(torch, 'compile') and callable(getattr(torch, 'compile')):
                    if not str(device).startswith('mps'):
                        # CUDA/CPU: enable inductor with autotune
                        wrapper = torch.compile(wrapper, mode='max-autotune')
                    #else:
                    #    wrapper = torch.compile(wrapper, backend='aot_eager', dynamic=True)
            except Exception:
                # Fall back without compilation if unsupported or fails
                pass'''
            return wrapper
        else:
            raise ValueError(f"Model {model_name} not found. Available models are: {list(self.versions.keys())}")

    resolve_name = staticmethod(resolve_model_name)

    @staticmethod
    def save_model(model, filepath):
        torch.save(model.state_dict(), filepath)

    @staticmethod
    def load_model(model, filepath):
        model.load_state_dict(torch.load(filepath, map_location="cpu", weights_only=True))
        model.eval()
        return model

class PermuteAxesWrapper(nn.Module):
    """Adapter that converts NHWC inputs to NCHW and preserves channels_last layout.

    The input adapter belongs to the trained model. Legacy CNNs take raw pixel
    values, while ImageNet-pretrained CNNs can carry RGB normalization buffers.
    """
    def __init__(self, channels, model, device):
        super(PermuteAxesWrapper, self).__init__()
        self.model = model
        self.normalize = Normalize(device=device, channels=channels)
        self._is_mps = str(device).startswith('mps')
        if self._is_mps:
            for layer in self.model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.register_forward_pre_hook(_contiguous_mps_batchnorm_input)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Older torchvision checkpoints consumed raw crops and stored a convolution
        # with the original input channel count. New checkpoints store RGB statistics.
        imagenet = "normalize.mean" in state_dict or "normalize.std" in state_dict
        if imagenet != isinstance(self.normalize, ImageNetCropNormalize):
            name, stem = next((name, layer) for name, layer in self.model.named_modules()
                              if isinstance(layer, nn.Conv2d))
            key = f"model.{name}"
            channels = state_dict[key + ".weight"].shape[1]
            bias = key + ".bias" in state_dict
            if channels != stem.in_channels or bias != (stem.bias is not None):
                restored = nn.Conv2d(channels, stem.out_channels, stem.kernel_size, stem.stride,
                                     stem.padding, stem.dilation, stem.groups, bias, stem.padding_mode,
                                     device=stem.weight.device, dtype=stem.weight.dtype)
                parent, _, child = name.rpartition(".")
                setattr(self.model.get_submodule(parent), child, restored)
            self.normalize = (ImageNetCropNormalize() if imagenet else Normalize(stem.weight.device, channels))
            self.normalize.to(stem.weight.device)

        # BatchNorm2d checkpoints carry running statistics. The historical MPS
        # GroupNorm replacements store only affine weights, including on RGB backbones.
        for name, layer in list(self.model.named_modules()):
            batch_norm = isinstance(layer, nn.BatchNorm2d)
            converted_group_norm = isinstance(layer, nn.GroupNorm) and hasattr(layer, "num_features")
            if not (batch_norm or converted_group_norm):
                continue
            key = f"model.{name}."
            if key + "weight" not in state_dict:
                continue
            has_stats = any(key + suffix in state_dict for suffix in
                            ("running_mean", "running_var", "num_batches_tracked"))
            if batch_norm == has_stats:
                continue
            channels = layer.num_features
            if has_stats:
                restored = SingletonSafeBatchNorm2d(channels, eps=layer.eps)
                if layer.weight.device.type == "mps":
                    restored.register_forward_pre_hook(_contiguous_mps_batchnorm_input)
            else:
                restored = nn.GroupNorm(_largest_divisor_leq(channels), channels, eps=layer.eps)
                restored.num_features = channels
            restored.to(device=layer.weight.device, dtype=layer.weight.dtype).train(layer.training)
            parent, _, child = name.rpartition(".")
            setattr(self.model.get_submodule(parent), child, restored)

        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, x):
        # Permute to channels first (N, H, W, C) -> (N, C, H, W)
        #if self._is_mps:
        #    x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        #else:
        #    x = x.permute(0, 3, 1, 2).contiguous()
        x = x.permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        x = self.normalize(x)
        #if self._is_mps:
        #     Ensure Normalize doesn't reintroduce default layout
        #     try:
        #         x = x.contiguous(memory_format=torch.channels_last)
        #     except Exception:
        #         x = x.contiguous()
        return self.model(x)

# Utilities
def _largest_divisor_leq(n: int, cap: int = 32) -> int:
    g = 1
    for k in range(1, min(n, cap) + 1):
        if n % k == 0:
            g = k
    return g

def replace_batchnorm2d_with_groupnorm(module: nn.Module) -> nn.Module:
    """Recursively replace nn.BatchNorm2d with nn.GroupNorm using a sensible group count.

    Copies affine parameters using the group counts used by legacy MPS checkpoints.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_channels = child.num_features
            num_groups = _largest_divisor_leq(num_channels, cap=32)
            if num_groups < 1:
                num_groups = 1
            gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=child.eps, affine=child.affine)
            # Back-compat for code that expects BatchNorm2d.num_features
            gn.num_features = num_channels
            if child.affine:
                with torch.no_grad():
                    gn.weight.copy_(child.weight)
                    gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            replace_batchnorm2d_with_groupnorm(child)
    return module

'''
    # Example usage
    model_fetcher = ModelFetcher()
    model_name = "resnet_18"
    num_classes = 10
    channels = 3  # For grayscale images
    image_width = 128
    image_height = 128
    device = 'mps'

    model = model_fetcher.get_model(model_name, num_classes, channels, image_width, image_height, device=device)
    print(model)

    # Example input
    input_tensor = torch.randn(16, image_height, image_width, channels).to(device)  # Batch size of 16, image size 224x224, 1 channel
    output = model(input_tensor)
    #print(output)
    print(output.shape, "trainable parameters = ", count_parameters(model))  # Should be (16, num_classes)
'''
