import re

PROMPT_TEXT = (
    "First identify the single most confident hand-object interaction region in the image.\n"
    "Select the interacting hand and the manipulated object in the region.\n"
    "Output one bbox for the hand and one bbox for the object.\n"
    "The hand bbox must tightly enclose the full hand, including the palm and all visible fingers.\n"
    "The hand bbox must exclude the arm and sleeve.\n"
    "The object bbox must tightly enclose the complete object being held, touched, or manipulated.\n"
    "If there are multiple possible regions, choose only the most confident one.\n"
    "Then answer all following questions by focusing only on the selected hand and object.\n"
    "Ignore everything outside this region.\n\n"
    "Output exactly in this line-based format:\n\n"
    "hand_bbox_2d: [x_min, y_min, x_max, y_max]\n"
    "object_bbox_2d: [x_min, y_min, x_max, y_max]\n"
    "description_1: short phrase for the most likely main object\n"
    "description_2: short phrase for another reasonable description of the same object\n"
    "description_3: short phrase for another reasonable description of the same object\n"
    "soft_description: vague visual phrase for inpainting, such as blue plastic object\n"
    "occluded_part: body or short phrase for the mainly hand-occluded object part\n\n"
    "recommended_description_key: description_1 or description_2 or description_3 or soft_description\n\n"
    "Optional additional line: occluders_description: short spatial description of foreground content actually hiding the target, or uncertain. Include forearm or other objects when supported by visible evidence; do not list mere background or touching objects.\n\n"
    "Output rules:\n"
    "1. The first line must be hand_bbox_2d.\n"
    "2. The second line must be object_bbox_2d.\n"
    "3. The hand_bbox_2d must be the tight bounding box of the selected interacting hand, including the full hand and all visible fingers, but excluding the arm, sleeve, body, background, and unrelated objects.\n"
    "4. The object_bbox_2d must be the tight bounding box of the selected manipulated object.\n"
    "5. The bbox coordinates must be normalized integers from 0 to 1000, in [x_min, y_min, x_max, y_max] format.\n"
    "6. All description lines must describe the complete physical object inside the selected region.\n"
    "7. Each description must be a simple English noun phrase suitable as an image segmentation prompt.\n"
    "8. The three descriptions should be different plausible names, synonyms, or category guesses for the same object.\n"
    "9. If the object category is uncertain, use the three descriptions to cover different reasonable guesses.\n"
    "10. If the object category is clear, use close synonyms or different levels of specificity.\n"
    "11. Put visual attributes before the category name, such as color, material, texture, shape, or simple appearance.\n"
    "12. Do not use clauses, verbs, prepositions, relationships, explanations, or full sentences in the description lines.\n"
    "13. Do not mention the person, hand, pose, action, background, brand names, printed text, uncertainty, or explanations in the description lines.\n"
    "14. Each description phrase must be 2 to 8 words.\n"
    "15. The soft_description must keep only broad visual attributes and end with object, such as blue plastic object, black metal object, or small round object.\n"
    "16. The soft_description must not name the object category, brand, function, or part.\n"
    "17. The occluded_part line must name the object part mainly hidden or held by the hand.\n"
    "18. If the hand mainly occludes or holds the main body of the object, output exactly: occluded_part: body.\n"
    "19. If the hand mainly occludes or holds a non-main part, output that part name, such as handle, grip, strap, lid, cap, rim, edge, tip, or nozzle.\n"
    "20. The occluded_part phrase must be either body or a 1 to 4 word part name.\n"
    "21. Do not use braces, pipes, quotes, bullets, numbering, or punctuation at the end of lines.\n"
    "22. Do not output any explanation before or after the required lines.\n"
    "23. Choose exactly one recommended_description_key from description_1, description_2, description_3, soft_description. Output the field name, not its text.\n"
    "24. This selection will guide BOTH completion of the hidden object and segmentation of the completed image. Select a category description only when the visible evidence gives you reasonable confidence in the complete object's identity.\n"
    "25. If description_1 confidently identifies the object, recommend description_1. If description_2 or description_3 is a more reliable description, select that field instead.\n"
    "26. If the object category is ambiguous, unfamiliar, or too occluded to identify confidently, recommend soft_description. Do not force a category guess.\n\n"
    "Good examples:\n"
    "hand_bbox_2d: [260, 220, 620, 860]\n"
    "object_bbox_2d: [420, 260, 760, 820]\n"
    "description_1: black phone stabilizer\n"
    "description_2: black tripod holder\n"
    "description_3: black tripod stand\n"
    "soft_description: black plastic object\n"
    "occluded_part: body\n"
    "recommended_description_key: soft_description\n\n"
    "hand_bbox_2d: [280, 260, 610, 800]\n"
    "object_bbox_2d: [500, 300, 760, 760]\n"
    "description_1: white ceramic mug\n"
    "description_2: white coffee cup\n"
    "description_3: white handled cup\n"
    "soft_description: white ceramic object\n"
    "occluded_part: handle\n"
    "recommended_description_key: description_1\n\n"
    "hand_bbox_2d: [180, 300, 560, 900]\n"
    "object_bbox_2d: [390, 330, 820, 850]\n"
    "description_1: green fabric pencil pouch\n"
    "description_2: green zipper pouch\n"
    "description_3: green soft case\n"
    "soft_description: green fabric object\n"
    "occluded_part: body\n"
    "recommended_description_key: description_1\n\n"
    "Bad examples:\n"
    "description_1: person holding object\n"
    "description_2: maybe a tripod\n"
    "description_3: black handle\n"
    "soft_description: black tripod object\n"
    "occluded_part: hand covers handle\n"
    "hand_bbox_2d: hand is near the center\n"
    "object_bbox_2d: object is near the center\n"
)


def parse_vlm_description(raw_description):

    parsed = {}
    valid_keys = {
        "hand_bbox_2d",
        "object_bbox_2d",
        "description_1",
        "description_2",
        "description_3",
        "soft_description",
        "occluded_part",
        "recommended_description_key",
        "occluders_description",
    }

    for line in raw_description.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue

        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip().rstrip("..;;,,")

        if not value:
            continue
        if key in valid_keys:
            parsed[key] = value

    return parsed


def parse_bbox_2d(bbox_value):

    if bbox_value is None:
        return None

    if isinstance(bbox_value, (list, tuple)):
        numbers = bbox_value
    else:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", str(bbox_value))

    if len(numbers) < 4:
        return None

    try:
        x1, y1, x2, y2 = [float(v) for v in numbers[:4]]
    except Exception:
        return None

    x1 = max(0.0, min(1000.0, x1))
    y1 = max(0.0, min(1000.0, y1))
    x2 = max(0.0, min(1000.0, x2))
    y2 = max(0.0, min(1000.0, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def union_bboxes_2d(bbox_a, bbox_b):

    box_a = parse_bbox_2d(bbox_a)
    box_b = parse_bbox_2d(bbox_b)

    if box_a is None or box_b is None:
        return None

    x1 = min(box_a[0], box_b[0])
    y1 = min(box_a[1], box_b[1])
    x2 = max(box_a[2], box_b[2])
    y2 = max(box_a[3], box_b[3])

    return [x1, y1, x2, y2]


def normalized_bbox_to_pixel(bbox_2d, image_width, image_height):

    if bbox_2d is None:
        return None

    x1, y1, x2, y2 = bbox_2d
    px1 = int(round(x1 / 1000.0 * image_width))
    py1 = int(round(y1 / 1000.0 * image_height))
    px2 = int(round(x2 / 1000.0 * image_width))
    py2 = int(round(y2 / 1000.0 * image_height))

    px1 = max(0, min(image_width - 1, px1))
    py1 = max(0, min(image_height - 1, py1))
    px2 = max(0, min(image_width - 1, px2))
    py2 = max(0, min(image_height - 1, py2))

    if px2 <= px1 or py2 <= py1:
        return None

    return [px1, py1, px2, py2]
