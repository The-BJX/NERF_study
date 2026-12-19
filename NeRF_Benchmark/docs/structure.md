# Project guide

## Existing project and teammate repositories

| Location | Role and entry points |
|---|---|
| Parent dataset/ | Original local captures. Keep source archives separate from converted frames. |
| Parent nerf_lab/common | data.py handles cameras and images, volume.py handles compositing, eval_utils.py supplies the teammate evaluation helpers. prior.py and sky.py support optional scene assumptions. |
| nerf_lab/realcap and dataset_tools | Calibrate the turntable, track the chessboard, construct masks, build datasets and verify rendered assets. |
| nerf_lab/nerf_classic and instant_ngp | Each has model.py and train.py. The classical network uses a coordinate MLP. The BJX PyTorch model uses learned hash features. |
| nerf_lab/gaussian_splatting | Gaussian parameters, rasterizer and gsplat backend, with a separate training entry point. Graphdeco results in this benchmark use the upstream repository. |
| Parent tools and TrajViewer | Capture diagnostics, COLMAP alignment, visual hull, experiment queues, reporting and interactive trajectory inspection. Remote launch tools are unnecessary for local execution. |
| repos/BJX | Independent teammate checkout. See [revisions](commits.txt) for source identities. |
| repos/Actsugu | baseline contains nerfmlp.py, training on Lego and Tiny NeRF, evaluation and GIF rendering. expreiments contains encoding, activation and sampling variants. failedtrain preserves unsuccessful attempts. |

## Local benchmark

Follow a run from its split to its report. Script paths are relative to scripts/.

| Component | Functions and outputs |
|---|---|
| environments and build scripts | Isolate Python dependencies and CUDA tools. build.cmd, fields.cmd, metadata.cmd and ngp.cmd build or prepare native integrations. |
| prepare.py | process and save convert metadata, preserve split identifiers and write processed inputs. See [data preparation checks](../scripts/prepare.py) and the [protocol](methods.md). |
| batch_run.py, stages.py, slot.py | Schedule configurations and acquire a training slot to serialize GPU use. |
| run.py | Data supplies scene inputs. Field and run connect model selection, ray sampling, optimization, checkpoints and measurement. |
| graph.py, nv.py | Graph wraps upstream Gaussian rendering. Native, verified and fit integrate NVlabs training and verify inputs. |
| original_fields.py, planes.py | select_field and Original dispatch upstream field classes. Planes supports separate approximation studies. Keep the labels distinct in [comparisons](../results/COMPARISON.md). |
| validation.py, score.py | track records intermediate validation. evaluate measures held-out image quality and rendering cost and writes visual outputs. |
| report.py, evidence.py, final_panels.py | Assemble matched panels, curves, geometry proxies and selected failure cases. |
| orbits.py | cams defines trajectories, make renders each method and video combines frames. Virtual views have no measured reference RGB. |
| status.py, audit.py | collect aggregates records. Audit verifies saved outputs against the expected views. Investigate individual results/metrics JSON records before interpreting missing values. |

Start with the [run instructions](../README.md), [protocol](methods.md) and [research notes](findings.md).
