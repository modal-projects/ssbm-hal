# HAL + Slippi server

import json
import os
import queue
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import modal
import modal.experimental

HAL_COMMIT = "37045d974116405dd690efea6109a1d83a2da868"
SLIPPI_URL = "https://github.com/project-slippi/Ishiiruka/releases/download/v3.7.0/Slippi_Online-x86_64.AppImage"
VIRTUALGL_URL = "https://github.com/VirtualGL/virtualgl/releases/download/3.1.3/virtualgl_3.1.3_amd64.deb"

DELAY = 2  # Slippi's default online input delay
REPLAN = 2  # the timing HAL was trained and evaluated with
DESIRED_RETURN = 120  # p99 of HAL's training returns: play to take stocks
STALL_SECONDS = 15  # Slippi sends 60 frames a second, menus included
DAY = 24 * 60 * 60  # Modal's longest call
FRESH_CALL_SECONDS = 12 * 60 * 60  # end each call between players long before DAY, so the limit never cuts a game

image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.14")
    .apt_install("clang", "curl", "git", "xvfb", "libegl1", "libgl1", "libglu1-mesa", "libgtk-3-0t64", "libasound2t64", "libusb-1.0-0")
    .run_commands(
        f"curl -fsSL -o /tmp/vgl.deb {VIRTUALGL_URL} && apt-get install -y /tmp/vgl.deb && rm /tmp/vgl.deb",
        f"cd /tmp && curl -fsSL -o slippi {SLIPPI_URL} && chmod +x slippi && ./slippi --appimage-extract >/dev/null"
        " && mv squashfs-root /opt/slippi && rm slippi",
        # render Dolphin on the GPU through EGL
        "printf '#!/bin/sh\\nexec vglrun -d egl /opt/slippi/usr/bin/dolphin-emu \"$@\"\\n' > /usr/local/bin/dolphin"
        " && chmod +x /usr/local/bin/dolphin",
        "pip install uv",
        f"git clone https://github.com/ericyuegu/hal /opt/hal && cd /opt/hal && git checkout {HAL_COMMIT}"
        " && UV_PROJECT_ENVIRONMENT=/usr/local uv sync --frozen --no-dev --inexact --no-managed-python",
        "cd /opt/hal && hf download ericyuegu/hal-base-250m-rc hal-250m.hal --local-dir .",
    )
)
app = modal.App("ssbm-hal", image=image)

with image.imports():
    import melee
    import torch

    import hal.sim.netplay
    from hal.eval.netplay import run_netplay_match
    from hal.eval.qualification import check_realtime_budget
    from hal.inference.action_sequence_artifact import load_action_sequence_policy
    from hal.inference.api import PreparedInferenceProfile, RuntimeConfig
    from hal.inference.client import InferenceUnavailable
    from hal.inference.engine import configure_inference_process, freeze_inference_runtime, start_inference_worker
    from hal.sim.netplay import ConnectAbandoned, DirectMenuDriver, FrameTimeout, DirectSelection, NetplaySession, NetplaySetup

    # HAL pins Slippi 3.6.4, but Slippi's servers now require 3.7.0
    hal.sim.netplay.tested_dolphin_version = lambda _: melee.console.DolphinVersion(
        mainline=False, version="3.7.0", build=melee.console.DolphinBuild.NETPLAY
    )

    # HAL waits out a dead connection at menus and in the countdown for its whole connect timeout,
    # so note when frames last arrived and give up sooner
    step = melee.Console.step

    def stamped_step(console, *args, **kwargs):
        global last_frame
        state = step(console, *args, **kwargs)
        if state is not None:
            last_frame = time.monotonic()
        return state

    melee.Console.step = stamped_step


@app.cls(
    gpu="H200",
    region="us-west",
    timeout=DAY,
    startup_timeout=20 * 60,
    min_containers=1,
    max_containers=1,
    volumes={"/iso": modal.Volume.from_name("melee-iso"), "/replays": modal.Volume.from_name("hal-replays", create_if_missing=True)},
    secrets=[modal.Secret.from_name("hal-slippi-account")],
)
@modal.concurrent(max_inputs=2)  # a new kiosk call can take over from an old one
class HAL:
    @modal.enter()
    def load(self):
        subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1280x720x24"])
        os.environ["DISPLAY"] = ":99"
        self.user_json = Path("/tmp/user.json")
        self.user_json.write_text(os.environ["HAL_SLIPPI_USER_JSON"])
        self.hal_code = json.loads(self.user_json.read_text())["connectCode"]

        # same setup as `hal-play`
        configure_inference_process()
        self.runtime = RuntimeConfig(1, (DELAY,), replan_interval_frames=REPLAN)
        self.policy = load_action_sequence_policy("/opt/hal/hal-250m.hal", compiled=True, kv_update_frames=REPLAN)
        budget = check_realtime_budget(self.policy, self.runtime, 0.0005, shape=(8, DELAY + 1))
        self.timing = next(t for t in budget.timings if t.physical_delay_frames == DELAY)
        profile = PreparedInferenceProfile(
            f"netplay-delay-{DELAY}", self.policy.checkpoint_sha256, "kv_cache",
            self.timing.prediction_horizon_frames, self.timing.fixed_prefix_frames, self.policy.prepared_update_shapes, 1,
        )
        freeze_inference_runtime()
        self.stack = ExitStack()
        self.client = self.stack.enter_context(start_inference_worker(self.policy, profile, 0.0005))
        torch.compiler.set_stance("fail_on_recompile")
        self.lock = threading.Lock()  # one Slippi account, so one session at a time
        self.latest = 0  # the newest serve call; older ones stop at their next menu

    @modal.exit()
    def close(self):
        self.stack.close()

    @modal.method()
    def serve(self, code: str):
        self.latest += 1
        call, stop, lines = self.latest, threading.Event(), queue.Queue()

        def abandoned():
            return stop.is_set() or self.latest != call

        threading.Thread(target=self.play, args=(code, abandoned, lines.put), daemon=True).start()
        try:
            while True:
                try:
                    line = lines.get(timeout=60)
                except queue.Empty:
                    yield "."  # heartbeat
                    continue
                if line is None:
                    return
                if isinstance(line, InferenceUnavailable):
                    modal.experimental.stop_fetching_inputs()  # the model is gone; get a fresh container
                    raise line
                yield line
        finally:
            stop.set()

    def play(self, code, abandoned, emit):
        deadline = time.monotonic() + FRESH_CALL_SECONDS
        with self.lock:
            iso = next(Path("/iso").glob("*.*iso"))
            while not abandoned() and time.monotonic() < deadline:
                emit(f"waiting for {code}")
                try:
                    self.session(iso, code, abandoned, deadline, emit)
                except InferenceUnavailable as error:
                    return emit(error)
                except ConnectAbandoned:
                    pass
                except Exception as error:
                    emit(f"session ended: {error!r}")
            emit("ending this call")
            emit(None)

    def session(self, iso, code, abandoned, deadline, emit):
        global last_frame
        driver = DirectMenuDriver(
            opponent_code=code,
            selection=lambda: DirectSelection(0, melee.Character.FOX, 0, melee.Stage.FINAL_DESTINATION, "IBDW#0"),
            lock_requests=lambda: 0,
            connect_timeout_seconds=10 * 60,
            idle_timeout_seconds=5 * 60,
            hold_seconds=5,
            hold_cap_seconds=30,
            probe_interval_seconds=2,
        )

        def on_live():
            driver.connected = True

        def abandoned_or_stalled():
            if time.monotonic() - last_frame > STALL_SECONDS:
                raise FrameTimeout(f"no frames for {STALL_SECONDS} s")
            return abandoned() or (not driver.connected and time.monotonic() > deadline)

        last_frame = float("inf")  # Dolphin can take a while to boot; time stalls from its first frame

        replays = Path("/replays", time.strftime("%Y%m%d-%H%M%S"))  # HAL repairs this folder's replays at teardown
        replays.mkdir()
        try:
            with NetplaySession(
                iso,
                dolphin_path="/usr/local/bin/dolphin",
                user_json_path=self.user_json,
                online_delay=DELAY,
                replay_dir=replays,
                realtime=True,
                graphics_backend="OGL",
                step_timeout_seconds=10,
                connect_timeout_seconds=15 * 60,  # past the driver's own timeouts
                connect_abandoned=abandoned_or_stalled,
                menu_driver=driver,
            ) as session:
                games = 0
                while True:
                    driver.begin_game()
                    result = run_netplay_match(
                        session,
                        NetplaySetup(melee.Character.FOX, code, local_code=self.hal_code),
                        self.client,
                        self.runtime,
                        self.timing,
                        player_identity="IBDW#0",  # play like Cody
                        policy_settings=lambda: (DESIRED_RETURN, 1.0),
                        max_frames=54_000,  # longer than an 8-minute game
                        rematch=games > 0,
                        on_live=on_live,
                        pause_seconds=60,
                    )
                    games += 1
                    emit(
                        f"game {games}: {result.game_fps:.1f} fps, inference p95 {result.inference_p95_ms:.1f} ms, "
                        f"{result.transport_correction_frames} corrected frames"
                    )
        finally:
            self.client.close_match()


def stream(code, lines):
    try:
        for line in modal.Cls.from_name("ssbm-hal", "HAL")().serve.remote_gen(code):
            lines.put(line)
    except Exception as error:
        lines.put(f"HAL stopped: {error!r}")
    lines.put(None)


if __name__ == "__main__":
    # keep HAL waiting for this Slippi code, calling it again if it stops or goes quiet
    code = sys.argv[1].upper()
    while True:
        lines = queue.Queue()
        threading.Thread(target=stream, args=(code, lines), daemon=True).start()
        while True:
            try:
                line = lines.get(timeout=3 * 60)  # HAL sends a heartbeat every minute
            except queue.Empty:
                print("no word from HAL in 3 minutes; calling it again", flush=True)
                break
            if line is None:
                break
            if line != ".":
                print(line, flush=True)
        time.sleep(5)
