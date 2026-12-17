import os
from collections import defaultdict
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from maze_rl.config import TrainConfig
from maze_rl.env import MazeTagEnv
from maze_rl.model import MazeActorCritic


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "consolab.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "consola.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_maze_frame(
    env: MazeTagEnv,
    game_num: int,
    update: int,
    total_updates: int,
    step: int,
    max_steps: int,
    cell: int = 26,
) -> Image.Image:
    header_h = 54
    board_px = env.size * cell
    img = Image.new("RGB", (board_px, board_px + header_h), (17, 17, 27))
    draw = ImageDraw.Draw(img)

    font_title = _load_font(16, bold=True)
    font_sub = _load_font(13, bold=False)

    tag_str = "Game #0 (Random)" if update == 0 else f"Game #{game_num:,}  (Upd {update}/{total_updates})"
    draw.text((10, 6), tag_str, fill=(235, 240, 255), font=font_title)
    draw.text((10, 28), f"Coins: {env.episode_coins}", fill=(250, 204, 21), font=font_sub)
    draw.text((110, 28), f"Tags: {env.episode_tags}", fill=(248, 113, 113), font=font_sub)
    draw.text((205, 28), f"Step: {step}/{max_steps}", fill=(166, 173, 200), font=font_sub)

    gap = 6
    seg_w = (board_px - gap * (env.num_coins - 1)) // env.num_coins
    for ci in range(env.num_coins):
        x_start = ci * (seg_w + gap)
        x_end = x_start + seg_w
        ttl_frac = max(0.0, 1.0 - env.coin_timers[ci] / max(1, env.coin_ttl))
        fill_w = int(seg_w * ttl_frac)
        draw.rectangle([x_start, header_h - 3, x_end, header_h - 1], fill=(38, 41, 56))
        if fill_w > 0:
            draw.rectangle([x_start, header_h - 3, x_start + fill_w, header_h - 1], fill=(250, 204, 21))

    for r in range(env.size):
        for c in range(env.size):
            x0 = c * cell
            y0 = header_h + r * cell
            x1 = x0 + cell - 1
            y1 = y0 + cell - 1
            if env.grid[r, c] == 1:
                draw.rectangle([x0, y0, x1, y1], fill=(64, 68, 90), outline=(45, 48, 66))
                draw.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], fill=(76, 81, 106))
            else:
                draw.rectangle([x0, y0, x1, y1], fill=(24, 26, 36), outline=(32, 35, 48))

    rc = cell // 4
    for coin in env.coins:
        if coin is None:
            continue
        cr, cc = coin
        cx = cc * cell + cell // 2
        cy = header_h + cr * cell + cell // 2
        draw.ellipse(
            [cx - rc, cy - rc, cx + rc, cy + rc],
            fill=(250, 204, 21),
            outline=(202, 138, 4),
            width=2,
        )

    def draw_team(positions: list[tuple[int, int]], fill_color: tuple[int, int, int], outline_color: tuple[int, int, int]) -> None:
        grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, pos in enumerate(positions):
            grouped[pos].append(idx)

        for (r, c), members in grouped.items():
            cnt = len(members)
            if cnt == 1:
                offsets = [(0, 0)]
                rad = cell // 3
            elif cnt == 2:
                offsets = [(-4, -3), (4, 3)]
                rad = cell // 4 + 1
            else:
                offsets = [(0, -4), (-4, 3), (4, 3)]
                rad = cell // 4

            for ox, oy in offsets[:cnt]:
                px = c * cell + cell // 2 + ox
                py = header_h + r * cell + cell // 2 + oy
                draw.ellipse(
                    [px - rad, py - rad, px + rad, py + rad],
                    fill=fill_color,
                    outline=outline_color,
                    width=2,
                )

    draw_team(env.blue_pos, (59, 130, 246), (191, 219, 254))
    draw_team(env.red_pos, (239, 68, 68), (254, 202, 202))

    return img.convert("P", palette=Image.Palette.ADAPTIVE, colors=64)


def render_title_card(
    grid_size: int,
    game_num: int,
    update: int,
    total_updates: int,
    coins: int,
    tags: int,
    cell: int = 26,
) -> Image.Image:
    header_h = 54
    w = grid_size * cell
    h = grid_size * cell + header_h
    img = Image.new("RGB", (w, h), (17, 17, 27))
    draw = ImageDraw.Draw(img)

    font_big = _load_font(28, bold=True)
    font_mid = _load_font(17, bold=False)

    title = "GAME #0" if update == 0 else f"GAME #{game_num:,}"
    sub1 = "Before Training (Random)" if update == 0 else f"Update {update} / {total_updates}"
    sub2 = f"Result: {coins} Coins  |  {tags} Tags"

    draw.text((w // 2, h // 2 - 36), title, fill=(255, 255, 255), font=font_big, anchor="mm")
    draw.text((w // 2, h // 2 + 4), sub1, fill=(147, 197, 253), font=font_mid, anchor="mm")
    draw.text((w // 2, h // 2 + 34), sub2, fill=(250, 204, 21), font=font_mid, anchor="mm")

    return img.convert("P", palette=Image.Palette.ADAPTIVE, colors=32)


def record_eval_clip(
    cfg: TrainConfig,
    blue_model: MazeActorCritic,
    red_model: MazeActorCritic,
    device: torch.device,
    game_num: int,
    update: int,
) -> dict[str, Any]:
    blue_model.eval()
    red_model.eval()

    eval_env = MazeTagEnv(
        grid_size=cfg.grid_size,
        braid_prob=cfg.braid_prob,
        num_blue=cfg.num_blue,
        num_red=cfg.num_red,
        num_coins=cfg.num_coins,
        coin_ttl=cfg.coin_ttl,
        max_steps=cfg.gif_steps,
    )
    ob_b, ob_r = eval_env.reset()
    frames = [render_maze_frame(eval_env, game_num, update, cfg.total_updates, 0, cfg.gif_steps)]

    with torch.no_grad():
        for step in range(1, cfg.gif_steps + 1):
            b_t = torch.from_numpy(ob_b).to(device)
            r_t = torch.from_numpy(ob_r).to(device)

            b_act, _, _, _ = blue_model.get_action_and_value(b_t)
            r_act, _, _, _ = red_model.get_action_and_value(r_t)

            ob_b, ob_r, _, _, done, _ = eval_env.step(b_act.cpu().numpy(), r_act.cpu().numpy())
            frames.append(
                render_maze_frame(eval_env, game_num, update, cfg.total_updates, step, cfg.gif_steps)
            )
            if done:
                break

    blue_model.train()
    red_model.train()

    clip_path = os.path.join(cfg.gif_dir, f"upd_{update:04d}_game_{game_num:06d}.gif")
    duration_ms = int(1000 / cfg.gif_fps)
    frames[0].save(
        clip_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )

    print(f"  [GIF] Saved clip: {clip_path} (Coins: {eval_env.episode_coins}, Tags: {eval_env.episode_tags})")
    return {
        "path": clip_path,
        "game_num": game_num,
        "update": update,
        "coins": eval_env.episode_coins,
        "tags": eval_env.episode_tags,
    }


def stitch_progress_gif(cfg: TrainConfig, clips_meta: list[dict[str, Any]]) -> None:
    if not clips_meta:
        return

    all_frames = []
    duration_ms = int(1000 / cfg.gif_fps)
    card_frames = max(6, int(cfg.gif_fps * 1.1))

    for meta in clips_meta:
        card = render_title_card(
            cfg.grid_size,
            meta["game_num"],
            meta["update"],
            cfg.total_updates,
            meta["coins"],
            meta["tags"],
        )
        all_frames.extend([card] * card_frames)

        with Image.open(meta["path"]) as im:
            for frame in ImageSequence.Iterator(im):
                all_frames.append(frame.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=64))

    out_path = os.path.join(cfg.gif_dir, "progress_all.gif")
    all_frames[0].save(
        out_path,
        save_all=True,
        append_images=all_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    print(f"\n[GIF] Stitched timelapse ({len(clips_meta)} games): {os.path.abspath(out_path)}")
