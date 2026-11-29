# Data Card

Get the data and put into `data/raw/`:

## [SUN RGB-D](https://rgbd.cs.princeton.edu/) [main dataset]

Pre-processed data:
* on [HuggingFace](https://huggingface.co/datasets/wyrx/SUNRGBD_seg)
* using this version in the project
* Run 
    ```
    python -m scripts.download_sunrgbd
    ``` 
    from the project root to download it.


Raw data (original source):
* download `SUNRGBD.zip` and `SUNRGBDtoolbox.zip` from [here](https://rgbd.cs.princeton.edu/challenge.html)
* You can also use command-line tool `curl` to download directly from the official Princeton server *if you get warnings through the browser*:
    ```
    curl -O https://rgbd.cs.princeton.edu/data/SUNRGBD.zip
    ```
    ```
    curl -O https://rgbd.cs.princeton.edu/data/SUNRGBDtoolbox.zi
    ```

The dataset is publicly available for **non-commercial academic research**. If you use this dataset in your research, cite the CVPR 2015 paper (Song et al.)

    ```
    @inproceedings{song2015sun,
    title={SUN RGB-D: A RGB-D Scene Understanding Benchmark Suite},
    author={Song, Shuran and Lichtenberg, Samuel P and Xiao, Jianxiong},
    booktitle={Proceedings of 28th IEEE Conference on Computer Vision and Pattern Recognition},
    pages={567--576},
    year={2015}
    }
    ```

## **ADE20k** [backup dataset] 

* Official Github repo [here](https://github.com/CSAILVision/ADE20K) but it only includes sample data and links to the access website.

* The access website doesn't work *(and it seems to be a problem brought up by multiple people)* so we take the data source from [HuggingFace](https://huggingface.co/datasets/1aurent/ADE20K). License: **Creative Commons BSD-3 License Agreement**

**Citation:**

```
@inproceedings{8100027,
    title      = {Scene Parsing through ADE20K Dataset},
    author     = {Zhou, Bolei and Zhao, Hang and Puig, Xavier and Fidler, Sanja and Barriuso, Adela and Torralba, Antonio},
    year       = 2017,
    booktitle  = {2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
    volume     = {},
    number     = {},
    pages      = {5122--5130},
    doi        = {10.1109/CVPR.2017.544},
    keywords   = {Image segmentation;Semantics;Sun;Labeling;Visualization;Neural networks;Computer vision}
    }
    @misc{zhou2018semantic,
    title         = {Semantic Understanding of Scenes through the ADE20K Dataset},
    author        = {Bolei Zhou and Hang Zhao and Xavier Puig and Tete Xiao and Sanja Fidler and Adela Barriuso and Antonio Torralba},
    year          = 2018,
    eprint        = {1608.05442},
    archiveprefix = {arXiv},
    primaryclass  = {cs.CV}
    }
```

## [CIM-WV](https://datahub.hku.hk/articles/dataset/Supporting_data_for_CIM-WV_A_2D_semantic_segmentation_dataset_of_rich_window_view_contents_in_high-rise_high-density_Hong_Kong_based_on_photorealistic_City_Information_Models_/24647487) [evaluation dataset]

**Citation:**

```
@article{li2024cim,
title={CIM-WV: A 2D semantic segmentation dataset of rich window view contents in high-rise, high-density Hong Kong based on photorealistic city information models},
author={Li, Maosu and Yeh, Anthony GO and Xue, Fan},
journal={Urban Informatics},
volume={3},
number={1},
pages={12},
year={2024},
publisher={Springer}
}
```

---

### **Discarded**: [StructScan3D](https://github.com/ishraqrc/StructScan3D)
* reason: when inspecting the data, we noticed inconsistent labels (e.g., `Window` was class 2, 4, or 6).