

from torchvision.models import vgg19, VGG19_Weights  # type: ignore[reportMissingImports]

def load_vgg19():
    model = vgg19(weights=VGG19_Weights.DEFAULT).features

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    model.eval()

    return model


def extract_features(image, model):
    features = {}

    style_layers = {
        "0": "style1",
        "5": "style2",
        "10": "style3",
        "19": "style4",
        "28": "style5"
    }

    content_layer = "21"

    x = image

    for name, layer in model._modules.items():
        x = layer(x)

        if name in style_layers:
            features[style_layers[name]] = x

        if name == content_layer:
            features["content"] = x

    return features

