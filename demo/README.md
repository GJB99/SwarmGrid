# Bundled simulation recordings

The **Synthetic demo** contains 12 camera views of five ten-second scenes. These are simulations created with NVIDIA Isaac Sim. The warehouse names in the app are illustrative. No employees, physical camera feeds or real incidents are represented.

## Source and modifications

Source and owner — NVIDIA Corporation, [PhysicalAI WorldModel Synthetic Warehouse Operations Scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes/tree/d5b88d3abcf659f304a107f4336b71b4e2159133), revision `d5b88d3abcf659f304a107f4336b71b4e2159133`. See the [OpenMDW License Agreement 1.1](LICENSE.OpenMDW-1.1). Keep these notices and the license with the derived data. The [dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes) describes the original simulation.

- [samples.json](samples.json) identifies the source URLs, simulation runs, per-view original file hashes, derived video hashes and hand-drawn image zones. The source shards are 0, 1, 2, 12 and 13 of the forklift and pedestrian scenario.
- [build_samples.py](../scripts/build_samples.py) rescales each view to 960 × 540, encodes H.264 at the source 30 fps and removes audio. Each matching `.json.gz` file holds the extracted reference boxes every third frame in normalized coordinates.
- [predictions.json.gz](predictions.json.gz) contains [recorded model outputs](../training/Candidate.md) and timing metadata, keyed by video checksum. [run_samples.py](../scripts/run_samples.py) generates these outputs directly from the video. Its checkpoint comes from a fine-tuned [Ultralytics YOLO26n](https://docs.ultralytics.com/models/yolo26/). See the [Ultralytics terms](https://www.ultralytics.com/license).
- SwarmGrid computes tracks and events from the predictions at startup. The optional **Reference** layer and the [evaluator](../docs/evaluation.md) use the separately stored simulator boxes. Hiding or showing that layer cannot affect a decision or cause an event to appear.

From the project root, `python -m scripts.evaluate` verifies and scores the existing bundle offline. The [held-out replay](../docs/holdout.md) uses six other runs. Its raw media and the training data are outside the demo.

## Rebuild only in a working copy

With the training and vision dependencies installed, run `python -m scripts.build_samples` and then `python -m scripts.run_samples`. The first command retrieves missing source ranges. The second needs local weights. Both commands replace generated files here. Encoder versions and prediction timings can change checksums. The saved evaluator recognizes the two recorded checkpoint hashes. Keep the original bundle and published reports together for comparison.
