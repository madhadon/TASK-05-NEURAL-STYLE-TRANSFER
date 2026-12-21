
import torch  # type: ignore[reportMissingImports]
import torch.nn.functional as F  # type: ignore[reportMissingImports]

from utils import load_image, save_image, gram_matrix, device
from model import load_vgg19, extract_features

print("=" * 45)
print("       NEURAL STYLE TRANSFER")
print("=" * 45)

# Load input images
content = load_image("images/content.jpg")
style = load_image("images/style.jpg")

# Load pretrained VGG19
model = load_vgg19().to(device)

# Extract content and style features
content_features = extract_features(content, model)
style_features = extract_features(style, model)

# Calculate style Gram matrices
style_grams = {
    layer: gram_matrix(style_features[layer])
    for layer in style_features
    if layer.startswith("style")
}

# Initialize generated image
generated = content.clone().requires_grad_(True)

optimizer = torch.optim.Adam([generated], lr=0.02)

style_weight = 1000000
content_weight = 1

print("\nGenerating artistic image...")

# Optimization
for step in range(301):

    optimizer.zero_grad()

    generated_features = extract_features(generated, model)

    # Content loss
    content_loss = F.mse_loss(
        generated_features["content"],
        content_features["content"]
    )

    # Style loss
    style_loss = torch.tensor(0.0, device=device)

    for layer in style_grams:
        generated_gram = gram_matrix(
            generated_features[layer]
        )

        style_loss += F.mse_loss(
            generated_gram,
            style_grams[layer]
        )

    total_loss = (
        content_weight * content_loss
        + style_weight * style_loss
    )

    total_loss.backward()
    optimizer.step()

    with torch.no_grad():
        generated.clamp_(0, 1)

    if step % 50 == 0:
        print(
            f"Step {step}/300 | "
            f"Loss: {total_loss.item():.4f}"
        )

# Save final output
save_image(generated, "generated_output.jpg")

print("\nStyle transfer completed!")
print("Output saved as generated_output.jpg")

