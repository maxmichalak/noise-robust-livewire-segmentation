# Noise-robust Livewire segmentation

This project is based on my bachelor’s thesis. I adapted the noise model of [Drees et al.](https://arxiv.org/abs/2206.00947) to [Livewire](https://doi.org/10.1006/gmip.1998.0475) to trace an object’s outline from a few clicks, even when noise makes the boundary hard to see.

## Why compare neighborhoods?

A single bright pixel can be noise. The algorithm uses nearby pixels to estimate which intensities are plausible on each side of a possible boundary.

| 1 · Separate the samples | 2 · Compare the distributions |
| :---: | :---: |
| <img src="results/drees-neighborhoods.png" width="205" alt="Shared pixels assigned to the blue or red neighborhood"> | <img src="results/drees-bhattacharyya.png" width="410" alt="Two distributions over the Poisson rate and their green overlap measure"> |
| [Drees et al. (2022), Fig. 3](https://arxiv.org/pdf/2206.00947#page=6) | [Drees et al. (2022), Fig. 1, right panel](https://arxiv.org/pdf/2206.00947#page=5) |

The dashed windows share four pixels. Each contributes to just one sample. The blue and orange curves show the plausible photon rates for those samples. The green area gives the **Bhattacharyya coefficient**. Less overlap makes a step along the boundary cheaper. Livewire connects successive clicks by finding the path with the lowest total cost.

For more details on neighborhood selection and the derivation of the edge weights, see the [paper by Drees et al.](https://arxiv.org/abs/2206.00947).

## How well does it follow the S?

The two curves of the S run close together, so a shortcut can cut off an entire bend. All three examples use Livewire with the same 12 anchors under **strong Poisson noise**. The red contours show how the result changes when the edge weights come from Drees et al., [Bian and Jiang’s t-test](https://doi.org/10.1007/978-3-319-54427-4_41) or [Grady’s intensity-based weighting](https://doi.org/10.1109/TPAMI.2006.233).

| Reference and anchors | Drees et al. | Bian & Jiang | Grady |
| :---: | :---: | :---: | :---: |
| ![Reference S with 12 anchors](results/2022/anchors-12.png) | ![Weights from Drees et al. preserve both bends](results/2022/poisson-points-12-drees.png) | ![The t-test contour cuts across the upper bend](results/2022/poisson-points-12-bian.png) | ![Grady weights produce a shortcut across the upper bend](results/2022/poisson-points-12-grady.png) |

**With 12 anchors, the method by Drees et al. achieved a mean Jaccard score of about 0.92**, compared with 0.88 for Bian and Jiang’s t-test and 0.38 for Grady. Jaccard measures how closely the recovered area matches the reference, with 1 indicating a perfect match.

<img src="results/2022/poisson-anchors.png" width="600" alt="Mean Jaccard score for six weighting methods as the anchor count decreases from twelve to three">

*2022 experiment · 100 noisy S images per setting · Background and foreground Poisson rates of 1 and 2. The horizontal axis shows the number of anchors, decreasing from left to right. The orange curve shows the Poisson model of Drees et al. The plot also includes [Bian and Jiang’s Gaussian model](https://doi.org/10.1007/978-3-319-48680-2_61).*

The advantage depends on the guidance available. With six anchors, the same method scored about 0.72. With five it fell to about 0.18, close to the other methods. At that noise level, the missing anchor made it much easier to cut across the S.

## Try it locally

The demo uses fixed windows on either side of each step. It generates a new noisy S and measures the resulting mask separately from the experiment above.

```sh
python -m pip install -r requirements.txt
python demo.py
python demo.py --interactive
```

The first run uses 12 preset anchors. In interactive mode, click around the S in order, right-click to undo and press **Enter** to close the contour. Each run saves the comparison and mask in `output/`. Try `python demo.py --model poisson` for photon-count noise.
