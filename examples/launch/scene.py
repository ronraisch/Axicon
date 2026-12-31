"""Render a six-second overhead traffic clip at 30 fps."""

import cv2
import numpy as np


def road():
    rng = np.random.default_rng(42)
    im = np.zeros((720, 720, 3), np.uint8)
    im[:] = (31, 26, 23)

    def rect(x, y, w, h, c):
        cv2.rectangle(im, (x, y), (x + w, y + h), c, -1)

    for x in [0, 545]:
        for y in range(-13, 720, 115):
            for k in [0, 86]:
                w, h = rng.integers(48, 78, 2)
                shade = int(rng.integers(32, 79))
                col = (shade + 14, shade + 4, shade)
                xx = x + k + 3
                rect(xx + 12, y + 17, w, h, (12, 12, 10))
                rect(xx, y, w, h, col)
                rect(xx, y, w, 2, (117, 102, 98))
                for i in range(4):
                    rect(xx + 7, y + 8 + i * 8, 23, 5, (41, 34, 28))
                for i in range(3):
                    cv2.circle(im, (xx + w - 11, y + 10 + i * 10), 4, (96, 89, 76), 1)
    for left in (188, 366):
        rect(left, 0, 166, 720, (59, 52, 47))
        for x in (left + 4, left + 162):
            rect(x, 0, 1, 720, (163, 153, 148))
        for x in [left + 56, left + 111]:
            for y in range(0, 720, 37):
                rect(x, y, 1, 15, (137, 126, 118))
        for y in range(0, 720, 90):
            rect(left - 7, y, 4, 24, (215, 181, 162))
            rect(left - 7, y + 24, 4, 24, (36, 53, 214))
    return np.clip(im.astype(float) + rng.normal(0, 4, (720, 720, 1)), 0, 255).astype(
        np.uint8
    )


def draw(im, t):
    palette = [
        (208, 201, 197),
        (23, 19, 17),
        (254, 98, 68),
        (31, 78, 245),
        (108, 96, 87),
    ]
    for k, x in enumerate([216, 271, 326, 394, 449, 504]):
        speed = [143, 195, 231, -247, -173, -121][k]
        for j in range(5):
            y = int((j * 191 + k * 73 + speed * t) % 955) - 65
            lime = (j + k * 2) % 4 == 0
            c = (35, 251, 202) if lime else palette[(j + k) % 5]

            def panel(dx, dy, w, h, color):
                a = y + dy if speed > 0 else y - dy - h
                cv2.rectangle(im, (x + dx, a), (x + dx + w, a + h), color, -1)

            panel(-7, -17, 22, 46, (19, 18, 17))
            panel(-10, -21, 20, 42, c)
            panel(-9, -22, 18, 44, c)
            panel(-8, -14, 16, 26, (27, 23, 19))
            panel(-7, -9, 14, 13, c)
            for offset in [-9, 5]:
                panel(offset, 19, 4, 2, (240, 235, 228))
                panel(offset, -22, 4, 2, (23, 36, 247))
    return im


if __name__ == "__main__":
    static = road()
    clip = cv2.VideoWriter(
        "traffic.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (720, 720)
    )
    if not clip.isOpened():
        raise RuntimeError("MPEG-4 encoder unavailable")
    for i in range(180):
        clip.write(draw(static.copy(), i / 30))
    clip.release()
