"""
Fine-tune Faster R-CNN on the collected dataset.

Run:
    python3 train.py

Resumable: if checkpoints/last.pt exists it picks up from the next epoch,
so a closed laptop costs at most one epoch.
"""

import json
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

CLASSES = ["button", "input", "link", "image"]
NUM_CLASSES = len(CLASSES) + 1          # +1 for background at label 0

EPOCHS = 20
BATCH_SIZE = 2                          # raise to 4 if memory allows
LR = 0.005
SEED = 5330


class CocoUIDataset(Dataset):
    """Reads one of the COCO files written by to_coco.py."""

    def __init__(self, coco_path, images_dir, hflip=False):
        coco = json.loads(Path(coco_path).read_text())
        self.images_dir = Path(images_dir)
        self.images = coco["images"]
        self.hflip = hflip

        self.by_image = {}
        for ann in coco["annotations"]:
            self.by_image.setdefault(ann["image_id"], []).append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        meta = self.images[i]
        img = Image.open(self.images_dir / meta["file_name"]).convert("RGB")

        boxes, labels = [], []
        for ann in self.by_image.get(meta["id"], []):
            x, y, w, h = ann["bbox"]
            if w < 2 or h < 2:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        tensor = TF.to_tensor(img)

        # Random horizontal flip. The boxes have to flip with the image.
        if self.hflip and torch.rand(1).item() < 0.5:
            tensor = tensor.flip(-1)
            width = tensor.shape[-1]
            boxes = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([meta["id"]]),
        }
        return tensor, target


def collate(batch):
    # Images have different numbers of objects, so a batch stays two lists.
    return tuple(zip(*batch))


def build_model(num_classes=NUM_CLASSES):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
        weights="COCO_V1",
        box_score_thresh=0.05,
        box_detections_per_img=300,     # pages hold far more objects than VOC photos
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    torch.manual_seed(SEED)

    device = pick_device()
    print("device:", device)

    out = Path("checkpoints")
    out.mkdir(exist_ok=True)

    train_set = CocoUIDataset("data/coco/train.json", "data/raw/images", hflip=True)
    print(f"{len(train_set)} training images")

    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=collate, num_workers=2)

    model = build_model().to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS)

    start_epoch = 1
    history = []

    last = out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=device)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        history = state.get("history", [])
        print(f"resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        running, t0 = 0.0, time.time()

        for step, (images, targets) in enumerate(loader, 1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            losses = model(images, targets)
            loss = sum(losses.values())

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"loss became {loss.item()} at epoch {epoch} step {step}; "
                    f"lower LR")

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            running += loss.item()
            if step % 25 == 0:
                done = step * BATCH_SIZE
                rate = (time.time() - t0) / step
                left = (len(loader) - step) * rate / 60
                print(f"  epoch {epoch}  step {step}/{len(loader)}  "
                      f"loss {running/step:.4f}  ~{left:.0f} min left")

        scheduler.step()
        mins = (time.time() - t0) / 60
        epoch_loss = running / len(loader)
        history.append({"epoch": epoch, "loss": epoch_loss, "minutes": mins})
        print(f"epoch {epoch}: loss {epoch_loss:.4f}  ({mins:.1f} min)")

        torch.save({"model": model.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "history": history}, last)
        (out / "history.json").write_text(json.dumps(history, indent=2))

    print("\ndone. weights in checkpoints/last.pt")


if __name__ == "__main__":
    main()
