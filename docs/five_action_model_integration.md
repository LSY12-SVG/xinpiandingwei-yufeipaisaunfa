# Five-Action Model Integration

Put action-chain GLB files under:

```text
data/assets/twin_models/glb/
```

The front-end reads:

```text
data/assets/twin_models/manifests/action_chain_manifest.json
```

## Pose Models

Default names:

```text
step_01_loading.glb
step_02_fly_capture.glb
step_03_mark_detect.glb
step_04_compensation.glb
step_05_pass_or_alarm.glb
```

Optional branch poses:

```text
step_05_pass.glb
step_05_recapture.glb
step_05_alarm.glb
```

## Motion Parts

Optional split part files:

```text
gantry_frame.glb
camera_head.glb
xytheta_stage.glb
carrier.glb
substrate.glb
conveyor.glb
```

When pose models contain nodes named like `camera_head`, `xytheta_stage`,
`carrier`, or `substrate`, the front-end extracts their transforms and
interpolates the live motion parts between poses.

If names differ, edit `part_aliases` in the manifest.

## Fallback Rules

- Missing pose models: use the existing procedural workstation animation.
- Missing split parts: use built-in geometry and current `top_camera.glb` /
  `gantry_xy.glb` where available.
- Pose models without matching part names: crossfade whole pose models instead
  of per-part interpolation.
