# Vision: CNNs and transfer learning

**Why it matters:** for almost every real image task, a pretrained backbone with a new head beats a model trained from scratch, in a fraction of the time and data.

<div class="dia"><svg viewBox="0 0 640 150" role="img" aria-label="Transfer learning: a pretrained backbone, either frozen or fine-tuned with a small learning rate, feeds a new Linear head sized for your classes."><rect class="b" x="20" y="40" width="80" height="50"/><text x="30" y="70">image</text><rect class="y" x="130" y="30" width="300" height="70"/><text x="150" y="60" class="ty">pretrained backbone (ResNet18)</text><text x="150" y="85" class="ty">frozen, or fine-tuned with a small LR</text><rect class="g" x="460" y="40" width="160" height="50"/><text x="470" y="70">new head: Linear(512, C)</text><line class="ln" x1="100" y1="65" x2="130" y2="65"/><line class="ln" x1="430" y1="65" x2="460" y2="65"/><text x="20" y="135" class="m">frozen BatchNorm layers go in eval(): requires_grad=False doesn't stop running stats</text></svg></div>

## Image tensors
- Batches are `(B, C, H, W)` float tensors.
- Normalize per channel with the statistics the model was trained on (ImageNet mean and std for most pretrained models).
- Use `torchvision.transforms.v2` for augmentation.

## A CNN block
`Conv2d → BatchNorm2d → ReLU`, then downsample with `MaxPool2d` or a stride-2 conv. Finish with global average pooling and a `Linear`.

## Augment training data only
- Training: random crop, horizontal flip, and so on.
- Validation and test: resize and normalize **only**. Random augmentation at eval adds noise to the metric.

## Transfer learning, step by step
1. **Load pretrained weights:** `resnet18(weights=ResNet18_Weights.DEFAULT)`. `DEFAULT` points at the best available weights.
2. **Replace the head:** `model.fc = nn.Linear(512, n_classes)`.
3. **Choose:**
   - **Freeze** the backbone and train only the head: fast, works with little data.
   - **Fine-tune** everything with a smaller LR: better when you have more data.
4. **Use the matching preprocessing:** `weights.transforms()` gives the resize, crop and normalization those weights expect.

**The BatchNorm trap:** `requires_grad_(False)` freezes BN's weight and bias, but not its **running mean/var**. In `model.train()` they keep updating with your data, so a "frozen" backbone still drifts. Put frozen BN layers in `eval()` after every `model.train()` call.

## More models and speed
- `torchvision.models`: ResNet, EfficientNet, ConvNeXt, ViT, … For anything else, `timm.create_model("convnext_tiny", pretrained=True, num_classes=10)`.
- `model.to(memory_format=torch.channels_last)` plus bf16 autocast speeds up CNNs on modern GPUs.

## Exam traps
- New head, old preprocessing: mismatched normalization quietly costs accuracy.
- Augmentation on the validation set.
- Frozen weights ≠ frozen BatchNorm statistics.
- Fine-tuning a pretrained backbone with the from-scratch LR wrecks the pretrained features.

## Recap
- `(B, C, H, W)`, per-channel normalization, augment train only.
- Pretrained backbone + new head; freeze or fine-tune with a small LR.
- `weights.transforms()` and BN in `eval()` when frozen.
