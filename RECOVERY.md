# Original six-scene recovery

The six manipulation demos were originally archived in the combined project at commit `34fc5294b279e1f874b8c9b36e10e3fc9c226058`, under `experiments/scene_demos/SceneOperationAssets/`. That directory was later reduced to approved videos during a publication cleanup. Its absence from the combined repository's current `main` does not mean the source backups were lost.

This independent repository uses the original asset-root layout directly: `isaac/`, `simulation/`, and `blender/`. All **60 original source/configuration files** already in this repository were compared byte for byte with the archived commit and matched. [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json) records their hashes. The six video files currently published in this repository are retained unchanged.

## Restore the runtime inputs

The [original asset Release](https://github.com/real2worlds2real/scene_demos/releases/tag/scene-assets-2026-11-29) provides two ZIPs. Both are required; together they contain the six-scene models, room/robot assets, materials, textures, editable scenes and saved simulation/presentation inputs.

```sh
# From this repository root, using standard Python 3.11 or later:
python tools/restore_assets.py --download
```

The helper verifies each complete archive with SHA-256 before extraction, removes the original `SceneOperationAssets/` prefix, and restores **1,692 missing runtime files** into this checkout's root. It skips the original package README and the 60 source/configuration files already tracked here, so it does not replace this repository's source code. Existing files with different contents cause a clear error instead of being overwritten. Downloaded ZIPs are kept under `.downloads/`.

If you downloaded the two ZIPs manually, put them in the same directory and run:

```sh
python tools/restore_assets.py --archive-dir /path/to/downloaded-zips --check
python tools/restore_assets.py --archive-dir /path/to/downloaded-zips
```

Do not extract into two separate part-specific folders. The original ZIPs share one `SceneOperationAssets/` root; the helper adapts that root to this independent repository's layout.

## What the archives restore

| Location | Contents | Used by |
| --- | --- | --- |
| `isaac/assets/` | Franka, scraper, cutting props, room models and associated materials | cutting, sand, rope |
| `isaac/stages/sand-look/`, `isaac/stages/kitchen-full-floor-textures/` | stage textures | cutting and sand |
| `isaac/sand_replay/recording/` | scene, recorded robot motion and sand-density cache | final sand presentation |
| `blender/scenes/` | editable room and fragment scenes | honey, cup, turntable |
| `blender/cache/` | motion, liquid surfaces, fracture geometry and cached states | honey, cup, turntable |
| Other manifest-listed runtime paths | native physical stages and related data | corresponding task entry points |

The archives preserve their original bytes and upstream notices. They do not include the separate `pure_demos` snapshot, its older output videos/logs, or the room-orbit video archive. No cat implementation or unrelated demo is added. Archive contents are an asset/source backup, not a newly tested simulation or a fresh claim of task success.

## Software and rights

Runtime inputs alone do not install Isaac Sim, Isaac Lab, Newton, Blender, model weights or Python dependencies. Follow the recorded environments and per-task commands in the [README](README.md). The honey, cup and turntable presentation paths load cached states; the sand final presentation also uses motion/density reconstruction. Restoring these files does not turn a cached replay into a new physics solve.

The project owner requested restoration of these runtime inputs to this repository. Third-party software/model/texture rights and existing source notices remain with their respective owners; this recovery does not grant a new blanket license or establish that every component has the same license. Keep the original notices and apply the relevant terms for further use or redistribution.
