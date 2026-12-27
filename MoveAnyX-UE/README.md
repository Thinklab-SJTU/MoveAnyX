# MoveAnyX for Unreal Engine 5.8

MoveAnyX Team

Use a C++ project with an Editor target and close Unreal Editor. Install the matching SPEAR dependencies as described in the UE backend guide. Keep the unpacked kit outside the project.

From the MoveAnyX checkout, keep the SPEAR source checkout in spear and run

```sh
python MoveAnyX-UE/install.py --project ../MyGame/MyGame.uproject --check
python MoveAnyX-UE/install.py --project ../MyGame/MyGame.uproject
```

The installer checks the descriptor and source files, backs up a changed descriptor, and installs a single plugin under Plugins/MoveAnyX. It registers the SPEAR plugins at their existing location. Use --spear to supply a different SPEAR checkout. Keep that checkout available when building or launching. Build the project's Development Editor target.

The runtime provides navigation, contact solvers, skeletal playback and sensor mounts. The editor module provides animation nodes and locomotion setup. Camera recording needs a loaded level. Navigation additionally needs collision, navigation bounds and a compatible character with movement clips. Supply your own task assets. No game map, motion files, engine binaries or optional MuJoCo runtime are bundled.

To undo an installation, restore the descriptor from the .uproject.before-moveanyx backup and move only the newly installed MoveAnyX folder out of the project. Keep any later changes.


## Modules

MoveAnyX, SimCapture and EgoLocomotionEditor are modules inside one plugin. SimCapture provides the native sensors and capture interfaces. SPEAR is the external UE plugin suite required by the Python backend. UE supplies the engine plugins referenced by the descriptor.

The sample project uses the same installation steps. See the tutorials for required robot and motion assets.

Use the MoveAnyX Python API for scene control and camera capture. In the UE console, use MoveAnyX.SceneSpawnEgo, MoveAnyX.EgoWalk, MoveAnyX.EgoTurn, MoveAnyX.AnimPlay and MoveAnyX.SimCaptureStart for the corresponding local tools. The native RGB24 recorder uses its own instance_manifest.json. SPEAR instance IDs use the SPEAR geometry registry.

For the native console recorder, copy simcapture_sensors.example.json from the kit to the directory containing your .uproject and name the copy simcapture_sensors.json. Adjust the sensor offsets and bone names to match your character. Use SensorConfig when attaching sensors through the Python API.
