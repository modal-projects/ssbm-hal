# macOS tester

import argparse
import json
from pathlib import Path

import melee

LAUNCHER = Path.home() / "Library/Application Support/Slippi Launcher"
USER_JSON = Path.home() / "Library/Application Support/com.project-slippi.dolphin/Slippi/user.json"


def act(gs: melee.GameState, pad: melee.Controller) -> None:
    """walk at the opponent and jab."""
    me, opponent = gs.players.get(1), next((p for port, p in gs.players.items() if port != 1), None)
    if me is None or opponent is None:
        return
    dx = opponent.position.x - me.position.x
    pad.release_all()
    if abs(dx) > 25:
        pad.tilt_analog(melee.Button.BUTTON_MAIN, 1.0 if dx > 0 else 0.0, 0.5)
    elif gs.frame % 8 < 2:
        pad.press_button(melee.Button.BUTTON_A)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", required=True, help="HAL's connect code")
    code = parser.parse_args().code.upper()
    if json.loads(USER_JSON.read_text())["connectCode"] == code:
        raise SystemExit("Slippi Launcher is logged in as HAL; log in as yourself.")

    console = melee.Console(path=str(LAUNCHER / "netplay"), online_delay=2, fullscreen=False, user_json_path=str(USER_JSON))
    pad = melee.Controller(console=console, port=1)
    iso = json.loads((LAUNCHER / "Settings").read_text())["settings"]["isoPath"]
    console.run(iso_path=iso)
    assert console.connect() and pad.connect()

    menu = melee.MenuHelper()
    while True:
        gs = console.step()
        if gs is None:
            continue
        if gs.menu_state in (melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH):
            act(gs, pad)
        else:
            menu.menu_helper_simple(gs, pad, melee.Character.FOX, melee.Stage.FINAL_DESTINATION, connect_code=code, autostart=True)
        pad.flush()


if __name__ == "__main__":
    main()
