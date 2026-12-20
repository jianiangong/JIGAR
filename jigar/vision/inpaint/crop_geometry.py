import math


def square_crop(image_size, roi_box, target_size, area_fraction, margin_at_512=16):
    width, height = image_size
    x0, y0, x1, y1 = roi_box
    w, h = x1 - x0, y1 - y0
    fraction = margin_at_512 / 512.0
    if (
        min(w, h, target_size, width, height) <= 0
        or not 0 < area_fraction <= 1
        or not 0 <= fraction < 0.5
    ):
        raise ValueError("Invalid crop dimensions, area fraction or margin")
    side = max(math.ceil(math.sqrt(w * h / area_fraction)), math.ceil(max(w, h) / (1 - 2 * fraction)))
    while True:
        x = math.floor((x0 + x1 - side) / 2)
        y = math.floor((y0 + y1 - side) / 2)
        if min(x0 - x, y0 - y, x + side - x1, y + side - y1) >= side * fraction:
            break
        side += 1
    return (x, y, x + side, y + side), dict(
        crop_policy="hoi_centered_minimum_margin",
        minimum_margin_model_px=target_size * fraction,
        shift_from_centered_source_px=[0, 0],
        padding_source_ltrb=[
            max(0, -x),
            max(0, -y),
            max(0, x + side - width),
            max(0, y + side - height),
        ],
    )
