# Final model weights

The [index](index.csv) lists the final tensor files for the fixed-input and crop-size comparisons. A file contains the model state, including the buffers required for evaluation. Each `filename` is relative to this directory.

The fixed-input comparison has short-, full- and mixed-range weights for every model–dataset pair. The index calls full-range training `long`. The crop-size comparison has the two final SegFormer-B0/UAVid and DeiT-Tiny/NYU weights trained at different crop sizes.

Download the matching bundle from the [weights release](https://github.com/Visional0403/attention-rebalancing/releases/tag/weights-v1) and extract it into the repository root. The [evaluation command](../README.md#evaluate-a-model) implements the fixed-input attention-range protocol. The crop-size crossovers in Fig. 1c,e use the input-cropping and scoring procedure described in the paper's Methods.

## Model terms

| Backbone | Upstream model | Terms |
|---|---|---|
| SegFormer-B0 | [NVIDIA SegFormer](https://github.com/NVlabs/SegFormer) | [NVIDIA Source Code License for SegFormer](licenses/SegFormer.txt), for non-commercial research and evaluation |
| DeiT-Tiny | [Meta DeiT](https://github.com/facebookresearch/deit) | [Apache License 2.0](licenses/APACHE-2.0.txt) |
| Hiera-Tiny | [Meta Hiera-Tiny](https://huggingface.co/facebook/hiera-tiny-224-hf) | [CC BY-NC 4.0](licenses/CC-BY-NC-4.0.txt) |
| DINOv2-L | [Meta DINOv2](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) | [Apache License 2.0](licenses/APACHE-2.0.txt) |

The tensors are fine-tuned versions of the upstream models. The dataset providers supply the images and labels under their own terms.
