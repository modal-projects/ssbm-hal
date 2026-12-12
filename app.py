# HAL + Slippi server

import os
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
REPLAN = 2  # replan every 2 frames, HAL's strongest setting
STALL_SECONDS = 30  # Dolphin always emits frames, even at menus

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
    from hal.sim.netplay import NetplaySession, NetplaySetup

    # HAL pins Slippi 3.6.4, but Slippi's servers now require 3.7.0
    hal.sim.netplay.tested_dolphin_version = lambda _: melee.console.DolphinVersion(
        mainline=False, version="3.7.0", build=melee.console.DolphinBuild.NETPLAY
    )


@app.cls(
    gpu=["H200", "RTX-PRO-6000", "B200", "H100", "A100-80GB", "L40S"],
    region="us-west",
    timeout=24 * 60 * 60,
    min_containers=1,
    max_containers=1,
    volumes={"/iso": modal.Volume.from_name("melee-iso"), "/replays": modal.Volume.from_name("hal-replays", create_if_missing=True)},
    secrets=[modal.Secret.from_name("hal-slippi-account")],
)
class HAL:
    @modal.enter()
    def load(self):
        subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1280x720x24"])
        os.environ["DISPLAY"] = ":99"
        self.user_json = Path("/tmp/user.json")
        self.user_json.write_text(os.environ["HAL_SLIPPI_USER_JSON"])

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

        # if Dolphin stops producing frames, kill it so the session ends and HAL searches again
        self.last_frame = None  # set only while a session is running
        step = melee.Console.step

        def timed_step(console, *args, **kwargs):
            state = step(console, *args, **kwargs)
            if state is not None and self.last_frame is not None:
                self.last_frame = time.monotonic()
            return state

        melee.Console.step = timed_step
        threading.Thread(target=self.watchdog, daemon=True).start()

    def watchdog(self):
        while True:
            time.sleep(1)
            if self.last_frame is not None and time.monotonic() - self.last_frame > STALL_SECONDS:
                print("Dolphin stalled; restarting it", flush=True)
                subprocess.run(["pkill", "-9", "dolphin-emu"])
                self.last_frame = time.monotonic()

    @modal.exit()
    def close(self):
        self.stack.close()

    @modal.method()
    def serve(self, code: str):
        """Play `code` over Slippi Direct connect, game after game, and yield a line per event."""
        iso = next(Path("/iso").iterdir())
        while True:
            yield f"waiting for {code}"
            self.last_frame = time.monotonic()
            try:
                with NetplaySession(
                    iso,
                    dolphin_path="/usr/local/bin/dolphin",
                    user_json_path=self.user_json,
                    online_delay=DELAY,
                    replay_dir="/replays",
                    realtime=True,
                    graphics_backend="OGL",
                    connect_timeout_seconds=24 * 60 * 60,  # wait at character select as long as it takes
                ) as session:
                    games = 0
                    while True:
                        result = run_netplay_match(
                            session,
                            NetplaySetup(character=melee.Character.FOX, opponent_code=code),
                            self.client,
                            self.runtime,
                            self.timing,
                            player_identity="IBDW#0",  # play like Cody
                            policy_settings=lambda: (self.policy.return_p90, 1.0),
                            rematch=games > 0,
                        )
                        games += 1
                        yield (
                            f"game {games}: {result.game_fps:.1f} fps, inference p95 {result.inference_p95_ms:.1f} ms, "
                            f"{result.transport_correction_frames} corrected frames"
                        )
            except InferenceUnavailable:
                modal.experimental.stop_fetching_inputs()  # the model is gone; let the kiosk get a fresh container
                raise
            except Exception as error:
                yield f"session ended: {error!r}"
            finally:
                self.last_frame = None


if __name__ == "__main__":
    # keep HAL waiting for this Slippi code, restarting it if it ever stops
    code = sys.argv[1].upper()
    serve = modal.Cls.from_name("ssbm-hal", "HAL")().serve
    while True:
        try:
            for line in serve.remote_gen(code):
                print(line, flush=True)
        except Exception as error:
            print(f"HAL stopped: {error!r}", flush=True)
        time.sleep(5)
