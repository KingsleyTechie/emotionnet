# Data

The images are **not** included in this repository and must not be
redistributed with it. Download them yourself and follow each dataset's terms.

* **FER-2013** (Goodfellow et al., 2013): 48 x 48 grayscale faces collected
  from web searches, seven classes.
* **RAF-DB** (Li, Deng and Du, 2017): aligned colour face photographs, seven
  basic expression classes, labelled by many annotators per image. RAF-DB is released for non-commercial research
  after a request to its authors.

The notebooks used a private Kaggle copy that holds both datasets with this
layout:

```
facial-emotion-recognition2/
├── FER 2013/FER 2013/{train,test}/{angry,disgust,fear,happy,neutral,sad,surprise}/
└── RAF-DB/RAF-DB/{train,test}/{1,2,3,4,5,6,7}/
```

`training/prepare_data.py` accepts any folder tree that uses these folder names.
The source of each image is detected from its path (`fer` or `raf`).

## Label mapping

| Target class | FER-2013 folder | RAF-DB folder |
|---|---|---|
| happiness | happy | 4 |
| sadness | sad | 5 |
| anger | angry | 6 |
| surprise | surprise | 1 |
| neutral | neutral | 7 |
| (not used) | fear, disgust | 2 (fear), 3 (disgust) |

Fear and disgust were left out of this project. Disgust in particular is very
rare (547 FER-2013 images before de-duplication).

## Cleaning and split

1. MD5 of every file; images that appear with two different labels are removed
   entirely, other duplicates are kept once. This removes 1,470 files, 61 of them
   copies of 22 images with conflicting labels.
2. Files that cannot be decoded are removed (19).
3. Per class, after shuffling with seed 42: 500 test, 500 validation, up to
   4,000 training images. Only the training set of a short class is topped up
   by repetition.
4. A check confirms that no MD5 appears in two splits.
5. Highly similar images are counted: 28 of the 2,500 test images have a training
   or validation image with a pixel correlation of at least 0.98, and 179 of at
   least 0.90 (`results/near_duplicates.csv`).

Removal is uneven: surprise loses 13.22% of its files, the other classes 1.38% to
3.92% (`results/cleaning.csv`). One copy of every duplicate is kept and the classes
are balanced afterwards. Neither dataset gives usable identity labels, so the same
person may appear in more than one subset.

```bat
python training\prepare_data.py --data-root data\facial-emotion-recognition2 --out data\split.csv
```

## References

* Goodfellow, I. J., et al. (2013). Challenges in representation learning: a
  report on three machine learning contests. *ICONIP 2013*, LNCS 8228.
* Li, S., Deng, W., Du, J. (2017). Reliable crowdsourcing and deep
  locality-preserving learning for expression recognition in the wild.
  *CVPR 2017*.
* Tan, M., Le, Q. (2019). EfficientNet: rethinking model scaling for
  convolutional neural networks. *ICML 2019*.
* Zhang, H., Cisse, M., Dauphin, Y. N., Lopez-Paz, D. (2018). mixup: beyond
  empirical risk minimization. *ICLR 2018*.
* Yun, S., et al. (2019). CutMix: regularization strategy to train strong
  classifiers with localizable features. *ICCV 2019*.
