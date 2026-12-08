"""Три варианта аватара канала 640x640 + превью в круге."""
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
F = r"C:\Windows\Fonts"
S = 640


def font(name, size):
    return ImageFont.truetype(f"{F}\\{name}", size)


def gradient(top, bottom):
    img = Image.new("RGB", (S, S), top)
    d = ImageDraw.Draw(img)
    for y in range(S):
        t = y / (S - 1)
        d.line([(0, y), (S, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
    return img


def center_text(d, xy, text, f, fill):
    box = d.textbbox((0, 0), text, font=f)
    w, h = box[2] - box[0], box[3] - box[1]
    d.text((xy[0] - w / 2 - box[0], xy[1] - h / 2 - box[1]), text, font=f, fill=fill)


def bubble(d, box, fill, tail_left=True, r=48):
    d.rounded_rectangle(box, r, fill=fill)
    x0, y0, x1, y1 = box
    if tail_left:
        d.polygon([(x0 + 50, y1 - 4), (x0 + 30, y1 + 46), (x0 + 110, y1 - 4)], fill=fill)
    else:
        d.polygon([(x1 - 50, y1 - 4), (x1 - 30, y1 + 46), (x1 - 110, y1 - 4)], fill=fill)


def shadowed(base, draw_fn):
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(sh), (0, 0, 0, 90))
    sh = sh.filter(ImageFilter.GaussianBlur(10))
    base.alpha_composite(sh, (0, 10))
    draw_fn(ImageDraw.Draw(base), None)


# A — два пузыря: «א» и «Я»
def variant_a():
    img = gradient((30, 90, 200), (10, 40, 110)).convert("RGBA")

    def back(d, c):
        bubble(d, (120, 150, 400, 380), c or (255, 255, 255, 255), tail_left=True)

    def front(d, c):
        bubble(d, (250, 280, 530, 500), c or (255, 214, 64, 255), tail_left=False)

    shadowed(img, back)
    d = ImageDraw.Draw(img)
    center_text(d, (260, 262), "א", font("FrankRuehlCLM-Bold.ttf", 190), (20, 60, 150))
    shadowed(img, front)
    d = ImageDraw.Draw(img)
    center_text(d, (390, 388), "Я", font("arialbd.ttf", 170), (20, 40, 90))
    return img


# B — монограмма «АС» и ленточка «עב → РУ»
def variant_b():
    img = gradient((20, 70, 170), (8, 28, 80)).convert("RGBA")
    d = ImageDraw.Draw(img)
    d.ellipse((70, 70, 570, 570), outline=(255, 255, 255, 60), width=6)
    center_text(d, (320, 285), "АС", font("arialbd.ttf", 240), (255, 255, 255))
    d.rounded_rectangle((165, 405, 475, 485), 40, fill=(255, 214, 64))
    # иврит рисуем по буквам справа налево, без огласовок — без raqm это безопасно
    f = font("arialbd.ttf", 52)
    center_text(d, (232, 446), "עב", f, (20, 40, 90))  # «עב» визуально
    center_text(d, (320, 446), "→", f, (20, 40, 90))
    center_text(d, (405, 446), "РУ", f, (20, 40, 90))
    return img


# C — колонны (парламент) + полоса «перевод»
def variant_c():
    img = gradient((25, 85, 190), (10, 35, 100)).convert("RGBA")
    d = ImageDraw.Draw(img)
    white = (255, 255, 255)
    d.polygon([(150, 250), (320, 160), (490, 250)], fill=white)  # фронтон
    d.rectangle((150, 255, 490, 280), fill=white)
    for i in range(5):
        x = 175 + i * 66
        d.rectangle((x, 295, x + 30, 420), fill=white)
    d.rectangle((140, 430, 500, 455), fill=white)
    d.rounded_rectangle((150, 475, 490, 535), 30, fill=(255, 214, 64))
    center_text(d, (320, 505), "НА РУССКОМ", font("arialbd.ttf", 40), (20, 40, 90))
    return img


def circle_preview(img):
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, S, S), fill=255)
    out = Image.new("RGBA", (S, S), (24, 24, 24, 255))
    out.paste(img, (0, 0), mask)
    return out


variants = {"A": variant_a(), "B": variant_b(), "C": variant_c()}
sheet = Image.new("RGBA", (3 * 340 + 40, 400), (24, 24, 24, 255))
d = ImageDraw.Draw(sheet)
for i, (name, img) in enumerate(variants.items()):
    img.convert("RGB").save(f"{OUT}\\avatar_{name}.png")
    sheet.paste(circle_preview(img).resize((320, 320), Image.LANCZOS), (20 + i * 340, 20))
    center_text(d, (180 + i * 340, 370), name, font("arialbd.ttf", 32), (230, 230, 230))
sheet.convert("RGB").save(f"{OUT}\\avatars_preview.png")
print("ok")
