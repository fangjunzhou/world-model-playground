import socket
from io import BytesIO
from pathlib import Path

import pytest


@pytest.mark.parametrize("num_workers", [0, 2])
def test_streamed_subset(tmp_path: Path, num_workers: int) -> None:
    pytest.importorskip("ijepa")
    if num_workers:
        try:
            socket.socket(socket.AF_UNIX).close()
        except PermissionError:
            pytest.skip("The sandbox blocks Unix sockets for tensor sharing.")

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from ijepa.data import ImageNetBatches, accumulation_batches, plan_image_subset
    from PIL import Image
    from torch.utils.data import DataLoader

    paths = []
    image_ids = {}
    for index, count in enumerate((1, 5, 7, 2)):
        path = str(tmp_path / f"shard-{index}.parquet")
        paths.append(path)
        image_ids[path] = list(range(index * 20, index * 20 + count))
        rows = []
        for image_id in image_ids[path]:
            with BytesIO() as buffer:
                Image.new("RGB", (36, 40), (image_id, 12, 175)).save(buffer, "PNG")
                rows.append({"bytes": buffer.getvalue()})
        pq.write_table(pa.table({"image": rows}), path, row_group_size=2)

    with pytest.raises(ValueError, match="15 rows for a subset of 16"):
        plan_image_subset(paths, 16, 42)
    subset = plan_image_subset(paths, 13, 42)
    assert subset == plan_image_subset(paths[::-1], 13, 42)
    expected_ids = sorted(
        image_id for path, count in subset for image_id in image_ids[path][:count]
    )
    assert len(expected_ids) == 13

    dataset = ImageNetBatches(
        subset,
        microbatch_size=3,
        image_size=32,
        patch_size=4,
        seed=42,
        crop_scale=(0.3, 1.0),
        context_scale=(0.85, 1.0),
        target_scale=(0.15, 0.15),
        target_aspect_ratio=(1.0, 1.0),
    )
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        multiprocessing_context="spawn" if num_workers else None,
        persistent_workers=num_workers > 0,
        timeout=20 if num_workers else 0,
    )
    orders = []
    for epoch in (0, 1, 0):
        dataset.set_epoch(epoch)
        seen_ids = []
        steps = []
        for (images, context, targets), step_complete in accumulation_batches(
            loader, 4
        ):
            assert images.device.type == "cpu" and images.dtype == torch.uint8
            assert images.shape[1:] == (3, 32, 32)
            assert len(images) == len(context) == len(targets)
            assert not (context[:, :, None, None] == targets[:, None]).any()
            seen_ids.extend(images[:, 0, 0, 0].tolist())
            if step_complete:
                steps.append(len(seen_ids))
        assert sorted(seen_ids) == expected_ids
        assert steps == [4, 8, 12]
        orders.append(seen_ids)
    assert orders[0] != orders[1]
    assert orders[0] == orders[2]
