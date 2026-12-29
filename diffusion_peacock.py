import torch, requests, io, matplotlib.pyplot as plt
from PIL import Image, ImageOps
from torchvision import transforms
from diffusers import UNet2DModel, DDPMScheduler, AutoPipelineForImage2Image

assert torch.cuda.is_available(), "Turn on the T4 GPU (Runtime > Change runtime type), then run again"

def show(imgs, title):
    fig, ax = plt.subplots(1, len(imgs), figsize=(3*len(imgs), 3.3))
    if len(imgs) == 1:
        ax = [ax]
    for a, im in zip(ax, imgs):
        a.imshow(im)
        a.axis("off")
    fig.suptitle(title)
    plt.show()

## A & B. Take and load the dataset (50 peacock images from iNaturalist)
url = "https://api.inaturalist.org/v1/observations"
params = {"taxon_name": "Pavo cristatus", "photos": "true", "quality_grade": "research",
          "order_by": "votes", "per_page": 100}
images = []
for obs in requests.get(url, params=params, timeout=30).json()["results"]:
    try:
        link = obs["photos"][0]["url"].replace("square", "large")
        img = Image.open(io.BytesIO(requests.get(link, timeout=30).content)).convert("RGB")
        images.append(ImageOps.fit(img, (512, 512)))
    except Exception:
        continue
    if len(images) == 50:
        break
print("Images loaded:", len(images))

## C. Train a diffusion model for 50 epochs
tf = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
data = torch.stack([tf(i) for i in images])
loader = torch.utils.data.DataLoader(data, batch_size=8, shuffle=True)

model = UNet2DModel(sample_size=64, block_out_channels=(64, 128, 256, 256)).cuda()
scheduler = DDPMScheduler(num_train_timesteps=1000)
opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
losses = []
for epoch in range(50):
    total = 0
    for x in loader:
        x = x.cuda()
        noise = torch.randn_like(x)
        t = torch.randint(0, 1000, (len(x),), device="cuda")
        pred = model(scheduler.add_noise(x, noise, t), t).sample
        loss = torch.nn.functional.mse_loss(pred, noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    losses.append(total / len(loader))
    print(f"Epoch {epoch+1}/50  loss {losses[-1]:.4f}")
