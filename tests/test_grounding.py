from PIL import Image, ImageDraw

from r10a.grounding import Grounder, VisualMatch


def template():
    image = Image.new("RGB", (80, 36), "#3456aa")
    draw = ImageDraw.Draw(image)
    draw.rectangle((2, 2, 77, 33), outline="white", width=2)
    draw.text((18, 10), "SAVE", fill="white")
    return image


def test_visual_memory_follows_translation():
    part = template()
    screen = Image.new("RGB", (500, 300), "#202020")
    screen.paste(part, (300, 180))
    found = Grounder().locate(screen, part, expected=(90, 50))
    assert found.point == (340, 198)
    assert found.method == "template"


def test_visual_memory_follows_scale():
    part = template()
    screen = Image.new("RGB", (500, 300), "#202020")
    screen.paste(part.resize((100, 45), Image.Resampling.LANCZOS), (210, 130))
    found = Grounder().locate(screen, part)
    assert found.point == (260, 152)


def test_duplicate_targets_refuse_guessing_after_layout_change():
    part = template()
    screen = Image.new("RGB", (500, 300), "#202020")
    screen.paste(part, (110, 100))
    screen.paste(part, (350, 180))
    found = Grounder().locate(screen, part, expected=(20, 20))
    assert found.point is None and len(found.alternatives) == 2
    assert Grounder().locate(screen, part, expected=(130, 110)).point == (150, 118)


def test_flat_colour_cannot_match_everything():
    screen = Image.new("RGB", (500, 300), "red")
    found = Grounder().locate(screen, Image.new("RGB", (40, 30), "red"))
    assert found.point is None


def test_colour_state_change_is_not_accepted_by_correlation_alone():
    part = template()
    screen = Image.new("RGB", (500, 300), "#202020")
    recolored = Image.eval(part, lambda value: min(255, value + 70))
    screen.paste(recolored, (100, 100))
    assert Grounder().locate(screen, part).point is None


def test_ocr_fallback_rejects_similar_wrong_labels():
    matches = [VisualMatch((10, 10, 70, 30), 1.0, "ocr", "下書き保存"),
               VisualMatch((100, 10, 150, 30), 1.0, "ocr", "送信")]
    screen = Image.new("RGB", (500, 300), "white")
    found = Grounder(ocr=lambda image: matches).locate(screen, text="下書き保存")
    assert found.point == (40, 20) and found.method == "ocr"


def test_ocr_failure_does_not_create_coordinates():
    def fail(image):
        raise RuntimeError("missing language")
    found = Grounder(ocr=fail).locate(Image.new("RGB", (30, 30)), text="保存")
    assert found.point is None and "missing language" in found.reason


def test_horizontal_rules_cannot_invent_an_x_coordinate():
    field = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(field)
    draw.line((0, 100, 599, 100), fill="gray", width=2)
    draw.line((0, 166, 599, 166), fill="gray", width=2)
    part = field.crop((200, 99, 340, 167))
    found = Grounder().locate(field, part, expected=(310, 133))
    assert found.point is None
    assert not found.alternatives


def test_vertical_rules_cannot_invent_a_y_coordinate():
    field = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(field)
    draw.line((100, 0, 100, 399), fill="gray", width=2)
    draw.line((166, 0, 166, 399), fill="gray", width=2)
    part = field.crop((99, 150, 167, 290))
    assert Grounder().locate(field, part).point is None
