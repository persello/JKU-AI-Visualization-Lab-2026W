# Phase II methods research (web, sources opened unless marked)

Legend: [V] = read on the page/abstract/full text via fetch; [S] = only seen in a search snippet; [U] = could not verify, or my own inference.

## 1. Saliency for detectors (Grad-CAM, Grad-CAM++, EigenCAM, D-RISE)
- Grad-CAM: gradients flowing into a conv layer give a coarse class-specific heatmap, no retraining. Selvaraju, Cogswell, Das, Vedantam, Parikh, Batra, 2016 (IJCV 2019). https://arxiv.org/abs/1610.02391 [V]
- Grad-CAM++: weights feature maps by positive partial derivatives; better localisation and multiple instances per image. Chattopadhyay, Sarkar, Howlader, Balasubramanian, 2017 (WACV 2018). https://arxiv.org/abs/1710.11063 [V]
- EigenCAM: first principal component of a layer's activations; no gradients, no class scores, robust to classifier errors. Muhammad and Yeasin, "Eigen-CAM: Class Activation Map using Principal Components", 2020. https://arxiv.org/abs/2008.00299 [S: abstract text via search; fetch timed out]
- YOLO practice: the pytorch-grad-cam YOLOv5 tutorial uses EigenCAM because "most frameworks won't support computing gradients" for the detector, takes the second-to-last layer (just before the Detect head), needs no target function, and notes the map also lights up non-target regions (it crops heat to detected boxes). https://jacobgil.github.io/pytorch-gradcam-book/EigenCAM%20for%20YOLO5.html [V]
- D-RISE: black-box, random masks (default 5,000, 16x16 grid); score = IoU x cosine of class vectors x objectness (objectness dropped if none). Tested on YOLOv3 and Faster R-CNN. About 70 s/image for YOLOv3 on a V100; explains only high-confidence detections. Petsiuk et al., "Black-box Explanation of Object Detectors via Saliency Maps", CVPR 2021 (arXiv 2020). https://arxiv.org/abs/2006.03204 [V]
- Layer choice [U, my inference, consistent with the above]: use the neck outputs per stride (P3/P4/P5) feeding the head, not the backbone end. Run per level to see which stride carries a cone.
- Pitfalls specific to anchor-free / NMS-free heads [U]: I found no source on this. Plausible issues: gradient target is ambiguous (cls_* vs box_* branch; one-to-one vs one-to-many head), and a small cone with a below-threshold score has near-zero gradient for Grad-CAM. EigenCAM gives one map per layer, not per object, and is dominated by the strongest structure (large cones, background). Confidence drops on video therefore can only be shown with gradient-free or masking methods (D-RISE) or by probing.
- YOLO26 head facts (docs): optional one-to-one head gives NMS-free predictions (max 1,000 detections); the default one-to-many head still needs NMS; both heads are trained; DFL removed; STAL (small-target-aware label assignment) "improves positive label coverage for small objects". https://docs.ultralytics.com/models/yolo26/ [V]. Dual assignment origin: YOLOv10, Wang, Chen, Liu, Chen, Lin, Han, Ding, 2024, https://arxiv.org/abs/2405.14458 [S]

## 2. FPN levels and small objects
- FPN builds P2-P5 from backbone C2-C5 (strides 4, 8, 16, 32); in the Faster R-CNN version an RoI of size w x h goes to level k = floor(4 + log2(sqrt(wh)/224)), so small RoIs go to finer levels. Small-object AP rose 13.2 to 17.8 (Faster R-CNN) with the pyramid. Lin, Dollar, Girshick, He, Hariharan, Belongie, 2016/2017. https://arxiv.org/abs/1612.03144 [V via ar5iv]. Note: one-stage YOLO assigns by learned/task-aligned matching, not this formula; for P3 (stride 8) to P5 (stride 32), a cone of about 11-16 px height covers only 1.4-2 cells on P3 [U: arithmetic, no YOLO26-specific source].
- Label assignment decides who is positive: ATSS shows the anchor-based/anchor-free gap comes from how positives are defined; small objects get few positives under fixed IoU rules. Zhang, Chi, Yao, Lei, Li, 2019 (CVPR 2020). https://arxiv.org/abs/1912.02424 [V]
- Scale sensitivity: CNNs "are not robust to changes in scale"; small and large objects are hard at mismatched scales. Singh and Davis, SNIP, 2017 (CVPR 2018). https://arxiv.org/abs/1711.08189 [V]
- Root cause: downsampling removes small-object information. Cheng et al., "Towards Large-Scale Small Object Detection: Survey and Benchmarks", 2022. https://arxiv.org/abs/2207.14096 [S]
- YOLO26 offers a P2 head variant (yolo26-p2.yaml), no pretrained weights. Same docs page [V]. Useful as "what-if" for the talk, not tested by us.

## 3. Representation similarity and projections
- Linear CKA = ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F) on centred activations; invariant to orthogonal transforms and isotropic scaling, not to invertible linear maps; works when width exceeds sample count; weights high-variance directions; linear and RBF give similar results. Kornblith, Norouzi, Lee, Hinton, 2019. https://arxiv.org/abs/1905.00414 [V via ar5iv]
- Minibatch CKA: unbiased HSIC estimator averaged over minibatches, so no full-dataset activation storage and no batch-size bias. Nguyen, Raghu, Kornblith, 2020 (ICLR 2021). https://arxiv.org/abs/2010.15327 [V via ar5iv]. Same paper: high-capacity models show block structure in layer-by-layer CKA.
- Caveat: CKA can be changed a lot without changing function, so treat it as descriptive. Davari, Horoi, Natik, Lajoie, Wolf, Belilovsky, 2022. https://arxiv.org/abs/2210.16156 [S]
- t-SNE pitfalls: result depends on perplexity (compare several); cluster sizes and between-cluster distances are not meaningful; stop only after the layout stabilises; random data can show clumps. Wattenberg, Viegas, Johnson, "How to Use t-SNE Effectively", Distill 2016. https://distill.pub/2016/misread-tsne/ [V]
- UMAP/t-SNE distortion: Chari, Banerjee, Pachter, "The specious art of single-cell genomics", PLOS Comput Biol 2023, argue embeddings distort distances; a rebuttal says neighbourhood/class-preservation metrics still show useful structure. https://doi.org/10.1371/journal.pcbi.1011288 [S]
- Silhouette / cluster metrics: no source opened [U]. Practical advice [U]: compute silhouette or kNN label purity in the original feature space, not on the 2-D embedding; use the embedding only for display.

## 4. Domain shift between cameras / datasets
- Domain classifier / proxy A-distance: train a classifier to separate source from target features; PAD = 2(1 - 2 error). Ben-David, Blitzer, Crammer, Pereira, "Analysis of Representations for Domain Adaptation", NIPS 2006. https://proceedings.neurips.cc/paper_files/paper/2006/file/b1b0432ceafb0ce714426e9114852ac7-Paper.pdf [S]. Caveat from a citing paper (UDALM, https://arxiv.org/abs/2104.07078 [S]): PAD did not track target accuracy there, so use it to show a shift exists, not to predict recall.
- MMD: difference of kernel mean embeddings; kernel two-sample test. Gretton, Borgwardt, Rasch, Scholkopf, Smola, JMLR 2012 (arXiv 0805.2368, 2008). https://jmlr.csail.mit.edu/beta/papers/v13/gretton12a.html [S]; bandwidth choice matters (Schrab and Gretton, https://arxiv.org/abs/2110.15073 [S]).
- Mahalanobis distance on features: class-conditional Gaussians fitted on low- and high-level features; distance gives a confidence/OOD score. Lee, Lee, Lee, Shin, 2018. https://arxiv.org/abs/1807.03888 [V]. Use here: fit on one team's cone-crop features, score the others [my application, U].
- Detection-specific: image-level and instance-level shift (style, illumination, object appearance and size) hurts detectors; adversarial domain classifiers at both levels. Chen, Li, Sakaridis, Dai, Van Gool, "Domain Adaptive Faster R-CNN for Object Detection in the Wild", CVPR 2018. https://arxiv.org/abs/1803.03243 [S]

## 5. Motion blur and CNN features
- Blur sharply degrades a sharp-trained VGG-16 (top-5 90.9% to 61.0% at defocus radius 8) and raises prediction entropy; activations differ sharp vs blurred at every pooling layer; early-layer differences stay high even after blur fine-tuning, deep layers become near-invariant. Fine-tuning on defocus blur did not transfer to horizontal motion blur. Vasiljevic, Chakrabarti, Shakhnarovich, 2016. https://arxiv.org/abs/1611.05760 [V via ar5iv]. This supports "blur as wide as the cone": no deep-layer invariance for motion blur unless trained on it.
- Dodge and Karam, 2016: blur and noise hurt classifiers most; first-layer filter responses change slightly, last-layer responses change a lot. https://arxiv.org/abs/1604.04004 [S]

## 6. Linear probes
- Train linear classifiers on frozen features per layer; linear separability increases monotonically with depth (Inception v3, ResNet-50). Alain and Bengio, 2016. https://arxiv.org/abs/1610.01644 [V]
- Applying to YOLO [U, my design]: pool neck features (P3/P4/P5) in each GT box via RoIAlign or centre cell; probe for colour class, size bin, team/camera, blur level. Control with random labels and report per-level accuracy; low probe accuracy means not linearly decodable, not absent. No detector-specific probing paper was opened.

## 7. Visual analytics for a short talk
- Shneiderman, "The Eyes Have It" (1996): overview first, zoom and filter, then details on demand. https://webspace.science.uu.nl/~telea001/uploads/VACourse/Shneiderman96.pdf [S]
- Brushing and linking / coordinated views: no source opened [U]. Practical design [U]: one scatter of cone features (colour = class/team), linked size histogram and thumbnails of selected crops, per-level saliency on click; keep to 2-3 linked views; show the numeric Phase I metric next to each picture.

## Notes
- Two arXiv IDs I tried first returned unrelated papers (my wrong IDs); nothing from them is used.
- Independence rule respected: nothing under phase2/human-only/ or any arteljana branch was read.
