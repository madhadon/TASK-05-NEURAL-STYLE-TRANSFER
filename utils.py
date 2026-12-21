
import torch  # type: ignore[reportMissingImports]
from PIL import Image  # type: ignore[reportMissingImports]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def load_image(path, size=400):
    image = Image.open(path).convert("RGB").resize(
        (size, size), Image.Resampling.BICUBIC
    )
    image = torch.frombuffer(
        bytearray(image.tobytes()), dtype=torch.uint8
    ).reshape(size, size, 3)
    image = image.permute(2, 0, 1).float().div_(255).unsqueeze(0)
    return image.to(device)


def save_image(tensor, path):
    image = tensor.detach().cpu().squeeze(0)
    image = image.clamp(0, 1)

    image = image.mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous()
    Image.frombytes(
        "RGB", (image.shape[1], image.shape[0]), bytes(image.reshape(-1).tolist())
    ).save(path)


def gram_matrix(tensor):
    batch, channels, height, width = tensor.size()

    features = tensor.view(channels, height * width)

    gram = torch.mm(features, features.t())

    return gram / (channels * height * width)
