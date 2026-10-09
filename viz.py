"""
Live fly-brain visualisation (separate process, pygame).

Every FlyWire neuron is drawn at its real position in the brain (frontal view: x = left/right,
y = dorsal/ventral). Pixels glow with recent spiking; sensory input groups, motor neurons and
dopamine neurons are coloured. Side panels show inputs, motor outputs, car controls, dopamine.
"""
from __future__ import annotations

import multiprocessing as mp
import queue

import numpy as np

W, H = 760, 400          # brain image size
PANEL = 300
VIEW_W = 280             # "fly's view" column (road ahead, top-down, in the car's frame)


def make_pixel_map(ann_pos: np.ndarray):
    """ann_pos: (n, 2) neuron x, y in FlyWire voxel coords -> flat pixel index per neuron."""
    x, y = ann_pos[:, 0], ann_pos[:, 1]
    ok = np.isfinite(x) & np.isfinite(y)
    x0, x1 = np.nanpercentile(x, [0.2, 99.8]); y0, y1 = np.nanpercentile(y, [0.2, 99.8])
    px = np.clip(((x - x0) / (x1 - x0) * (W - 20) + 10), 0, W - 1)
    py = np.clip(((y - y0) / (y1 - y0) * (H - 20) + 10), 0, H - 1)
    px = np.where(ok, px, 0).astype(np.int64); py = np.where(ok, py, 0).astype(np.int64)
    return py * W + px, ok


def _draw_view(pygame, screen, big, font, view, x0, height):
    """Top-down road view in the car's frame: what the fly's road sense is built from."""
    pygame.draw.rect(screen, (14, 16, 24), (x0, 0, VIEW_W, height))
    screen.blit(big.render("FLY'S VIEW", True, (220, 220, 220)), (x0 + 10, 8))
    screen.blit(font.render("road ahead, 60 m", True, (140, 140, 150)), (x0 + 10, 32))
    if not view:
        return
    top, bottom = 60, height - 30
    scale = (bottom - top) / 65.0                       # px per metre
    cx = x0 + VIEW_W // 2

    def px(p):
        return int(cx + p[0] * scale), int(bottom - (p[1] + 5) * scale)

    left, right = [px(p) for p in view["left"]], [px(p) for p in view["right"]]
    if len(left) > 1:
        pygame.draw.polygon(screen, (48, 50, 58), left + right[::-1])          # asphalt
        pygame.draw.lines(screen, (235, 235, 235), False, left, 2)             # edges
        pygame.draw.lines(screen, (235, 235, 235), False, right, 2)
        if not view.get("one_way"):
            ctr = [px(p) for p in view["centre"]]
            for i in range(0, len(ctr) - 1, 2):                                # dashed centre line
                pygame.draw.line(screen, (240, 200, 60), ctr[i], ctr[i + 1], 2)
    for c in view.get("cars", []):                                               # other cars
        x, y = px(c)
        pygame.draw.rect(screen, (230, 90, 90), (x - int(0.95 * scale), y - int(2.3 * scale),
                                                  int(1.9 * scale), int(4.6 * scale)), border_radius=2)
    x, y = px((0, 0))                                                            # the fly's car
    pygame.draw.rect(screen, (250, 210, 40), (x - int(0.95 * scale), y - int(2.3 * scale),
                                              int(1.9 * scale), int(4.6 * scale)), border_radius=2)


def _run(q, base_img, group_px):
    import os, sys, traceback
    log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "viz.log")
    try:
        sys.stdout = sys.stderr = open(log, "w", buffering=1)
        _loop(q, base_img, group_px)
    except Exception:
        traceback.print_exc()


def _on_top():
    """Keep the brain window above the (full-screen) game window."""
    try:
        import ctypes
        import pygame
        hwnd = pygame.display.get_wm_info()["window"]
        ctypes.windll.user32.SetWindowPos(hwnd, -1, 20, 40, 0, 0, 0x0001 | 0x0040)  # TOPMOST, NOSIZE, SHOW
    except Exception as e:
        print("on-top failed:", e)


def _loop(q: mp.Queue, base_img: np.ndarray, group_px: dict):
    os_env = __import__("os").environ
    os_env["SDL_VIDEO_WINDOW_POS"] = "20,40"
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((W + PANEL + VIEW_W, H + 150))
    pygame.display.set_caption("Fruit fly brain (FlyWire, 138,639 neurons) - live")
    _on_top()
    print("brain window open")
    frame = 0
    font = pygame.font.SysFont("consolas", 15); big = pygame.font.SysFont("consolas", 20, bold=True)
    glow = np.zeros((H, W), np.float32)
    colors = {"input": (60, 160, 255), "motor": (255, 170, 40), "reward": (60, 255, 120), "punish": (255, 60, 60)}
    msg = None
    history = []
    clock = pygame.time.Clock()
    base_rgb = np.stack([base_img * 40] * 3, -1).astype(np.float32)
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
        try:
            while True:
                msg = q.get_nowait()
                if msg is None:
                    running = False
                    break
        except queue.Empty:
            pass
        if msg is not None and running:
            img = msg["img"].reshape(H, W)
            glow = glow * 0.6 + img
            history.append(msg["dopamine"]); history[:] = history[-260:]

        g = np.clip(glow * 2.5, 0, 1)
        rgb = base_rgb.copy()
        rgb[..., 0] += g * 255; rgb[..., 1] += g * 230; rgb[..., 2] += g * 140
        if msg is not None:
            for name, (pix, kind) in group_px.items():
                a = min(1.0, msg["groups"].get(name, 0) / 60.0)
                if a > 0.02:
                    c = np.array(colors[kind], np.float32)
                    rgb.reshape(-1, 3)[pix] = rgb.reshape(-1, 3)[pix] * (1 - a) + c * a
        surf = pygame.surfarray.make_surface(np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1))
        screen.fill((8, 8, 14))
        screen.blit(surf, (0, 0))
        screen.blit(big.render("frontal view  -  glow = spikes", True, (200, 200, 200)), (10, 8))

        if msg is not None:
            x = W + 12; y = 10
            def bar(label, v, vmax, col):
                nonlocal y
                screen.blit(font.render(f"{label:<14}{v:6.0f}", True, (220, 220, 220)), (x, y))
                pygame.draw.rect(screen, (40, 40, 50), (x + 165, y + 3, 110, 10))
                pygame.draw.rect(screen, col, (x + 165, y + 3, int(110 * min(1, max(0, v) / vmax)), 10))
                y += 19
            screen.blit(big.render("SENSORY IN (Hz)", True, colors["input"]), (x, y)); y += 24
            for k, v in msg["inputs"].items():
                bar(k, v, 200, colors["input"])
            y += 6
            screen.blit(big.render("MOTOR OUT (Hz)", True, colors["motor"]), (x, y)); y += 24
            for k, v in msg["outputs"].items():
                bar(k, v, 100, colors["motor"])
            y += 6
            screen.blit(big.render("CAR", True, (230, 230, 230)), (x, y)); y += 24
            st, th, br = msg["controls"]
            screen.blit(font.render(f"steer {st:+.2f}  {'REVERSE' if msg['reverse'] else 'DRIVE'}", True, (230, 230, 230)), (x, y)); y += 19
            bar("throttle", th * 100, 100, (80, 220, 80)); bar("brake", br * 100, 100, (230, 80, 80))
            screen.blit(font.render(f"speed {msg['speed']:5.1f} km/h", True, (230, 230, 230)), (x, y)); y += 19

        # dopamine trace
        y0 = H + 10
        screen.blit(big.render("DOPAMINE", True, (230, 230, 230)), (10, y0))
        if msg is not None:
            screen.blit(font.render(f"total {msg['total']:+.1f}", True, (230, 230, 230)), (130, y0 + 3))
            for i, ev in enumerate(msg["events"][-3:]):
                screen.blit(font.render(ev, True, (255, 120, 120) if "-" in ev else (120, 255, 150)), (W - 60, y0 + 3 + i * 18))
        mid = y0 + 85
        pygame.draw.line(screen, (70, 70, 80), (10, mid), (W + PANEL - 10, mid))
        for i, d in enumerate(history):
            h = int(np.clip(d, -10, 10) * 5.5)
            col = colors["reward"] if d > 0 else colors["punish"]
            pygame.draw.line(screen, col, (10 + i * 4, mid), (10 + i * 4, mid - h), 3)
        if msg is not None:
            _draw_view(pygame, screen, big, font, msg.get("view"), W + PANEL, H + 150)
        pygame.display.flip()
        frame += 1
        if frame % 100 == 0:
            _on_top()          # the game may grab the foreground again
        clock.tick(20)
    pygame.quit()


class BrainViz:
    def __init__(self, brain, input_groups: dict, output_groups: dict):
        import torch
        a = brain.ann
        pos = np.full((brain.n, 2), np.nan)
        pos[a.index.to_numpy()] = a[["pos_x", "pos_y"]].to_numpy() if "pos_x" in a else np.nan
        pix, ok = make_pixel_map(pos)
        self.pix = torch.as_tensor(pix, device=brain.dev)
        self.ok = torch.as_tensor(ok, device=brain.dev, dtype=torch.float32)
        base = np.bincount(pix[ok], minlength=W * H).reshape(H, W)
        base = np.clip(np.log1p(base) / 3.0, 0, 1)
        group_px = {}
        for k, idx in {**input_groups, **output_groups}.items():
            kind = "motor" if k in output_groups else ("reward" if k == "reward" else "punish" if k == "punish" else "input")
            p = np.unique(pix[idx.cpu().numpy()][ok[idx.cpu().numpy()]])
            # make small groups visible: dilate a little
            p = np.unique(np.concatenate([p + dx + dy * W for dx in (-1, 0, 1) for dy in (-1, 0, 1)]))
            group_px[k] = (np.clip(p, 0, W * H - 1), kind)
        self.brain = brain
        self.q = mp.Queue(maxsize=3)
        self.proc = mp.Process(target=_run, args=(self.q, base.astype(np.float32), group_px), daemon=True)
        self.proc.start()

    def send(self, inputs, outputs, groups, controls, reverse, speed, dopamine, total, events, view=None):
        import torch
        if self.q.full():
            return
        img = torch.zeros(W * H, device=self.brain.dev)
        img.index_add_(0, self.pix, self.brain.counts * self.ok)
        self.q.put_nowait(dict(img=img.cpu().numpy(), inputs=inputs, outputs=outputs, groups=groups,
                               controls=controls, reverse=reverse, speed=speed,
                               dopamine=dopamine, total=total, events=list(events), view=view))

    def close(self):
        try:
            self.q.put_nowait(None)
        except Exception:
            pass
