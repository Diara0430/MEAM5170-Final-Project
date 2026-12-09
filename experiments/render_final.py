"""Render representative throws of the realizable final configuration as GIFs and contact sheets.

Each clip reruns one throw from ``results/final`` seeds with the realizable configuration
(predictive contact, contact detection 20 ms late, no tactile forces; ``results/perception_audit``)
and replays it at quarter speed from 0.35 s before first contact to 0.6 s after. Overlays: the
true ball / object trail (orange), the wind force direction while it acts (blue arrow), the time
relative to first contact, and the outcome. The rendering only reads recorded states; it does not
influence the run. GIF because no video encoder is installed; a contact sheet PNG gives six
frames for print.

  python -m experiments.render_final --output results/videos
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from controllers import timing
from controllers.blind_hand import blind
from controllers.lead_closure import LeadClosure
from controllers.sphere_cage import SphereCageClosure
from experiments import shape_catch
from experiments.intercept_tracking import initial
from experiments.observed_long_arc import capture_center, throws
from experiments.wind_profiles import wind_for
from experiments.wind_rolling import run as ball_run
from scene_setup.scene import build_scene

# name: (task, condition, seed, case, caption)
CLIPS = {
    "ball_calm_success": ("ball", "calm", 4001, 0, "Ball, calm air"),
    "ball_steady_success": ("ball", "steady", 4001, 3, "Ball, steady cross-wind"),
    "ball_gust_success": ("ball", "gust", 4001, 4, "Ball, gust"),
    "ball_gust_failure": ("ball", "gust", 4001, 1, "Ball, gust (failure)"),
    "box_spinning_success": ("box", "-", 4001, 1, "Box spinning at 10 rad/s"),
    "rock_success": ("rock", "-", 4002, 1, "Rock"),
}
STEP = 5                      # record every 5 physics steps (10 ms)
BEFORE, AFTER = .35, .60      # clip window around first contact (s)
FRAME_MS = 40                 # display time per 10 ms of simulation: quarter speed
BG, INK, MUTED, TRAIL, WIND = "#172937", "#ffffff", "#9fb3c8", (1., .55, .15, 1.), (.22, .62, 1., 1.)


def simulate(task, condition, seed, case, object_policy="support"):
    timing.set_mode("fixed")
    model = build_scene("ball" if task == "ball" else task)
    center = capture_center(initial(model))
    frames = []

    def record(m, d, info, *_):
        step = round(float(d.time) / m.opt.timestep)
        if step % STEP == 0:
            frames.append(dict(t=float(d.time), qpos=d.qpos.copy(), contact=info["first_contact_s"]))

    for c, p, v, duration, *_ in throws(center, model.opt.gravity, seed):
        if c != case:
            continue
        if task == "ball":
            row = ball_run(model, seed, case, p, v, duration, condition, "original", "normal", "wind", .08,
                           hand_factory=blind(SphereCageClosure), contact_detection_delay=.020,
                           post_contact_object="predictive", record_frame=record)
            wind = wind_for(condition, seed, case, duration)
        else:
            row = shape_catch.simulate(model, seed, case, p, v, "normal", object_policy, shape=task,
                                       spins=(2., 5., 10.), hand_factory=blind(LeadClosure), grasp="early_close",
                                       contact_detection_delay=.020, post_contact_object="predictive",
                                       record_frame=record)
            wind = None
        return model, frames, row, wind
    raise ValueError("No such throw")


def add_sphere(scene, xyz, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius),
                        np.asarray(xyz, float), np.eye(3).ravel(), np.asarray(rgba, float))
    scene.ngeom += 1


def add_arrow(scene, start, vector, rgba):
    """Dotted arrow: spheres growing toward the tip (renders on every MuJoCo build)."""
    for k, fraction in enumerate(np.linspace(.15, 1., 8)):
        add_sphere(scene, np.asarray(start) + fraction * np.asarray(vector), .004 + .0012 * k, rgba)


def font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def outcome(row):
    if int(row["qualified"]):
        return "Held 2 s, fully qualified (peak accel ≤ 4 rad/s²)"
    if int(row["held"]):
        return f"Held 2 s; peak joint accel {float(row['peak_accel']):.1f} rad/s²"
    return "Not held during the observation window"


def render(name, spec, out, object_policy="support"):
    task, condition, seed, case, caption = spec
    model, frames, row, wind = simulate(task, condition, seed, case, object_policy)
    contact = next((f["contact"] for f in frames if f["contact"] is not None), None)
    if contact is None:
        raise ValueError(f"{name}: no contact")
    clip = [f for f in frames if contact - BEFORE - 1e-9 <= f["t"] <= contact + AFTER + 1e-9]
    model.vis.headlight.ambient[:] = [.38, .38, .38]
    model.vis.headlight.diffuse[:] = [.60, .60, .60]
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 960)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 540)
    data = mujoco.MjData(model)
    flight = model.joint("flight").qposadr[0]
    data.qpos[:] = clip[0]["qpos"]
    mujoco.mj_forward(model, data)
    at_contact = next(f for f in clip if f["t"] >= contact)
    data.qpos[:] = at_contact["qpos"]
    mujoco.mj_forward(model, data)
    palm = data.body("hand/palm_lower").xpos.copy()
    overview, close = mujoco.MjvCamera(), mujoco.MjvCamera()
    start = clip[0]["qpos"][flight:flight + 3]
    overview.lookat[:] = .65 * palm + .35 * start
    overview.azimuth, overview.elevation = 135, -8
    overview.distance = max(1.2, 1.6 * np.linalg.norm(start - palm))
    close.lookat[:] = palm
    close.azimuth, close.elevation, close.distance = 115, -25, .52
    big, small, title = font(18), font(15), font(20)
    pictures = []
    trail = []
    with mujoco.Renderer(model, height=540, width=960) as renderer:
        for f in clip:
            data.qpos[:] = f["qpos"]
            mujoco.mj_forward(model, data)
            ball = data.qpos[flight:flight + 3].copy()
            trail.append(ball)
            renderer.update_scene(data, camera=overview)
            for point in trail[:-1][::2]:
                add_sphere(renderer.scene, point, .007, TRAIL)
            if wind is not None and np.any(wind.at(f["t"])):
                a = wind.at(f["t"])
                add_arrow(renderer.scene, ball, .30 * a / np.linalg.norm(a), WIND)
            wide = Image.fromarray(renderer.render())
            renderer.update_scene(data, camera=close)
            for point in trail[:-1][-25:]:
                add_sphere(renderer.scene, point, .004, TRAIL)
            inset = Image.fromarray(renderer.render()).resize((384, 216))
            canvas = Image.new("RGB", (960, 600), BG)
            canvas.paste(wide, (0, 60))
            canvas.paste(inset, (960 - 384 - 12, 60 + 540 - 216 - 12))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((960 - 384 - 13, 60 + 540 - 216 - 13, 960 - 12, 60 + 540 - 12), outline=MUTED)
            draw.text((16, 10), caption, fill=INK, font=title)
            rel = 1000 * (f["t"] - contact)
            phase = "approach" if rel < 0 else ("impact" if rel < 40 else ("grasp" if rel < 300 else "hold"))
            draw.text((16, 38), f"t - contact = {rel:+5.0f} ms   ({phase})   quarter speed", fill=MUTED, font=small)
            draw.text((960 - 384 - 8, 60 + 540 - 216 - 34), "Palm close-up", fill=INK, font=small)
            legend = "orange: object trail" + ("   blue: wind force" if wind is not None and condition != "calm" else "")
            if condition == "gust":
                legend += (f"   gust acted {1000*(wind.onset-contact):+.0f} to "
                           f"{1000*(wind.onset+wind.length-contact):+.0f} ms from contact")
            draw.text((960 - 16 - draw.textlength(legend, font=small), 12), legend, fill=MUTED, font=small)
            if f is clip[-1] or rel >= AFTER * 1000 - 120:
                draw.text((16, 70), outcome(row), fill=INK, font=big)
            pictures.append(canvas)
    out.mkdir(parents=True, exist_ok=True)
    frames_q = [p.quantize(colors=200, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for p in pictures]
    durations = [FRAME_MS] * len(frames_q)
    durations[-1] = 1500
    frames_q[0].save(out / f"{name}.gif", save_all=True, append_images=frames_q[1:], duration=durations, loop=0,
                     optimize=True)
    picks = np.linspace(0, len(pictures) - 1, 6).round().astype(int)
    sheet = Image.new("RGB", (3 * 480, 2 * 300), BG)
    for k, i in enumerate(picks):
        sheet.paste(pictures[i].resize((480, 300)), ((k % 3) * 480, (k // 3) * 300))
    sheet.save(out / f"{name}_sheet.png")
    print(name, "frames", len(pictures), "held", row["held"], "qualified", row["qualified"], flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/videos"))
    parser.add_argument("--clips", nargs="+", choices=tuple(CLIPS), default=list(CLIPS))
    parser.add_argument("--object-policy", choices=("support", "predictive_tight25"), default="support")
    args = parser.parse_args()
    for name in args.clips:
        render(name, CLIPS[name], args.output, args.object_policy)


if __name__ == "__main__":
    main()
