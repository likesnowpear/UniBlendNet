import os
import torch
import cv2
import numpy as np

from utils import load_checkpoint
from utils_model import get_model


# ====== Configuration ============
INPUT_DIR = "./test"
OUTPUT_DIR = "./results"
CKPT_PATH = "./weights/checkpoint.pt"
# =================================


def read_img(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0


def save_img(path, img):
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img)


# ====== load model ======
model = get_model("ifblend")

if torch.cuda.device_count() >= 1:
    model = torch.nn.DataParallel(model)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[], gamma=0.6)

model, _ = load_checkpoint(CKPT_PATH, model, None, None)

model.eval()
if torch.cuda.is_available():
    model = model.cuda()


# ====== inference ======
os.makedirs(OUTPUT_DIR, exist_ok=True)
files = sorted(os.listdir(INPUT_DIR))

for name in files:
    print("Processing:", name)

    img = read_img(os.path.join(INPUT_DIR, name))
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)

    if torch.cuda.is_available():
        tensor = tensor.cuda()

    with torch.no_grad():
        out, _ = model(tensor)
        out = torch.clamp(out, 0, 1)

    out_img = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
    save_img(os.path.join(OUTPUT_DIR, name), out_img)

print("Done.")