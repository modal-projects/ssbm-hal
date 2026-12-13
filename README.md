# ssbm-hal

Play Super Smash Bros. Melee against [HAL](https://github.com/ericyuegu/hal).

## How it works

Slippi Dolphin and HAL run in a [deployed Modal App](https://modal.com/docs/guide/managing-deployments) with a GPU. Once live, players can play against it over Slippi netplay.

## Quickstart

Prerequisites:
- Slippi (installed locally)
- ISO (downloaded locally)

1. Upload the ISO to a [Modal Volume](https://modal.com/docs/guide/volumes):

```bash
uvx modal volume put melee-iso <local-path>
```

2. Create a separate Slippi account for HAL. Then, upload its `user.json` as a [Modal Secret](https://modal.com/docs/guide/secrets):

```bash
uvx modal secret create hal-slippi-account HAL_SLIPPI_USER_JSON="$(cat <user.json>)"
```

3. Deploy the App:

```bash
uvx modal deploy app.py
```

To redeploy, stop the live container with `uvx modal container stop <ID>` from `uvx modal container list`.

4. Start HAL waiting for your connect code:

```bash
uvx --with modal python app.py <YOUR#CODE>
```

Then you can play against it in Slippi via Direct play!

5. (Optional) For testing purposes:

```bash
uvx --with melee python local_bot.py --code <HAL#CODE>
```
