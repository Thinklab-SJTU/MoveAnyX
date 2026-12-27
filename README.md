<p align="center">
  <img src="assets/teaser.jpg" width="900" alt="MoveAnyX overview showing motion inputs, retargeting, object interactions, route adaptation, and multimodal sensing">
</p>

<h1 align="center">MoveAnyX: Any Animation, Any Skeleton, Any Motion, Any Route, Anywhere on Any Backend for Configurable Humanoid Data Generation</h1>

<p align="center"><strong>MoveAnyX Team</strong></p>

<p align="center">
  <a href="https://thinklab-sjtu.github.io/MoveAnyX/">Website</a> |
  <a href="https://thinklab-sjtu.github.io/MoveAnyX/docs/">Document</a> |
  <span>Paper</span>
</p>

<!-- Link Paper to the public version when a URL is available. -->

## Resources

The companion **MoveAnyX-Assets** repository ([ModelScope](https://www.modelscope.cn/models/MeteotCollector/MoveAnyX-Assets) | [Hugging Face](https://huggingface.co/Telkwevr/MoveAnyX-Assets)) provides original tutorial inputs, including Unreal Engine and Isaac Sim example scenes, humanoid models, original motion clips, and matching object assets. See the [asset guide](docs/assets.md) for the directory layout and the scripts that prepare gait, navigation, and replay data from these inputs.

## Quick start

Create a Conda environment with Python 3.11 and install MoveAnyX from source.

```bash
git clone https://github.com/Thinklab-SJTU/MoveAnyX.git
cd MoveAnyX
conda create -n moveanyx python=3.11 pip
conda activate moveanyx
python -m pip install -e .
```

Follow the [asset guide](docs/assets.md) and install either the [Unreal Engine and SPEAR backend](docs/README.md#ue-backend) or the [Isaac Sim backend](docs/README.md#isaac-sim-backend). Then run the [first example](docs/README.md#minimal-example) to record a G1 walking past a box.

## Tutorials

| Tutorial | Overview |
| --- | --- |
| [Sensors](docs/README.md#sensors) | Record synchronized first-person, third-person, and fixed views, then capture all supported sensor channels from one rig. |
| [Locomotion](docs/README.md#locomotion) | Walk a humanoid to a goal or through a sequence of waypoints. |
| [Retargeting and replay](docs/README.md#motion-retargeting-and-replay) | Prepare a motion from one of several sources, retarget it, and play it on the chosen humanoid. |
| [Object interaction retargeting](docs/contact-retargeting.md) | Run the default contact solver from raw HiPHI data and inspect the projected and refined motions. |
| [Retargeting evaluation](docs/retarget-evaluation.md) | Compare the main results and evaluate a fresh run from raw motion files. |
| [HOI Nav](docs/README.md#hoi-nav) | Use a specified animation to carry a prop along a route. The page also covers experimental motion search. |

## Repository layout

| Directory | Contents |
| --- | --- |
| [moveanyx/](moveanyx/) | Task and sensor interfaces, motion processing, and simulator backends |
| [MoveAnyX-UE/](MoveAnyX-UE/) | Unreal Engine plugin and installer |
| [examples/](examples/) | Standalone tutorial programs |
| [scripts/](scripts/) | Motion preparation, retargeting, and locomotion bank tools |
| [docs/](docs/) | Bilingual tutorials and Python API reference |

## License

MoveAnyX code, documentation, and project-owned assets in this repository are licensed under [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/), except where a separate license is stated. See the [repository license](LICENSE). Third-party components and assets retain their upstream licenses. See the [asset guide](docs/assets.md) for their sources and terms.
