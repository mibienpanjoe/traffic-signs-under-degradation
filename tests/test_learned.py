import numpy as np
import torch
from PIL import Image

from signs.detection import learned, report
from signs.detection.gtsdb import Box


def _tiny_config(**changes):
    values = {"min_size": 64, "max_size": 128, "pretrained": False, "workers": 0, "threads": 1}
    return learned.DetectorConfig(**{**values, **changes})


def test_boxes_round_trip_between_inclusive_and_continuous():
    box = Box(10, 20, 19, 39, 14)
    target = learned.to_target([box])
    assert target["boxes"].tolist() == [[10.0, 20.0, 20.0, 40.0]]
    assert target["labels"].tolist() == [1]
    assert learned.from_output(target["boxes"][0]) == (10, 20, 19, 39)
    empty = learned.to_target([])
    assert empty["boxes"].shape == (0, 4)


def test_training_photos_flip_their_boxes(tmp_path):
    (tmp_path / "images").mkdir()
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    image[5:15, 10:20] = 255
    Image.fromarray(image).save(tmp_path / "images" / "00000.png")
    boxes = {"00000.png": [Box(10, 5, 19, 14, 1)]}
    config = _tiny_config(flip=True)
    dataset = learned.TrainPhotos(tmp_path, ["00000.png"], boxes, config)
    seen = set()
    for epoch in range(8):
        dataset.epoch = epoch
        tensor, target = dataset[0]
        x1, y1, x2, y2 = target["boxes"][0].tolist()
        # The white square is where the box says, flipped or not.
        assert tensor[:, int(y1) : int(y2), int(x1) : int(x2)].min() == 1.0
        seen.add(x1)
    assert seen == {10.0, 40.0}


def test_model_trains_a_step_and_finds_boxes():
    torch.manual_seed(0)
    model = learned.build_model(_tiny_config())
    model.train()
    images = [torch.rand(3, 64, 96) for _ in range(2)]
    targets = [learned.to_target([Box(10, 10, 29, 29, 1)]), learned.to_target([])]
    losses = model(images, targets)
    assert {"loss_classifier", "loss_box_reg", "loss_objectness"} <= set(losses)
    sum(losses.values()).backward()
    found = learned.find(model, np.zeros((64, 96, 3), dtype=np.uint8), "00000.png")
    assert all(f.image == "00000.png" and 0 <= f.score <= 1 for f in found)


def test_named_boxes_take_the_classifier_answer():
    found = [learned.Found("00001.png", 5, 5, 24, 24, 0.9)]

    def classifier(crops):
        assert len(crops) == 1 and crops[0].size == (30, 30)
        return np.array([14]), np.array([0.8])

    image = np.zeros((40, 40, 3), dtype=np.uint8)
    (detection,) = learned.name_boxes(image, found, classifier)
    assert (detection.class_id, detection.category, detection.score) == (14, "other", 0.9)


def test_stage_table_uses_the_learned_labels():
    stages = [{"stage": "true signs", "signs": 1, "share": 1.0}]
    text = report.markdown({}, stages, "test", 0.5, report.LEARNED)
    assert "Faster R-CNN" in text and "score cut" in text
