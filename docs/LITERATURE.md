# Related work ledger — Thermal-privileged day→night person segmentation

Status column: how we know the paper exists / what it says.
- "search-verified" = title, authors, venue and link confirmed in web search results (2026-12-03, by a search subagent); only the abstract-level summary was read, not the full paper.
- "read" = we read the paper itself.
Never fill author names from memory; verify before citing.

## 0. Our blueprint
| Paper | Status | What we take |
|---|---|---|

## 1. Privileged information / cross-modal distillation (extra modality only at training time)
| Paper | Venue | Link | Status | Relation (agree / differ) |
|---|---|---|---|---|
| Xu et al., Learning Cross-Modal Deep Representations for Robust Pedestrian Detection | CVPR 2017 | https://openaccess.thecvf.com/content_cvpr_2017/html/Xu_Learning_Cross-Modal_Deep_CVPR_2017_paper.html (arXiv 1704.02431) | search-verified | Agree: thermal only in training helps an RGB pedestrian detector, the closest ancestor of our silhouette head. Differ: no domain adaptation, no pseudo labels. |
| Hoffman et al., Learning with Side Information through Modality Hallucination | CVPR 2016 | https://openaccess.thecvf.com/content_cvpr_2016/html/Hoffman_Learning_With_Side_CVPR_2016_paper.html | search-verified | Agree: hallucinate the privileged modality from RGB. Differ: depth features, no domain shift; we predict a pixel silhouette. |
| Medeiros et al., HalluciDet: Hallucinating RGB Modality for Person Detection Through Privileged Information | WACV 2024 | https://openaccess.thecvf.com/content/WACV2024/papers/Medeiros_HalluciDet_Hallucinating_RGB_Modality_for_Person_Detection_Through_Privileged_Information_WACV_2024_paper.pdf | search-verified | Privileged-information framing for person detection, but the opposite direction (IR at test). |
| Vu et al., DADA: Depth-Aware Domain Adaptation in Semantic Segmentation | ICCV 2019 | https://openaccess.thecvf.com/content_ICCV_2019/html/Vu_DADA_Depth-Aware_Domain_Adaptation_in_Semantic_Segmentation_ICCV_2019_paper.html | search-verified | Closest setting: privileged modality only in labeled source, UDA. Differ: depth, synthetic→real semantic seg, adversarial alignment; we use thermal, day→night instance seg, one-shot relabeling. |
| Bouzoulas et al., Automatic Labelling for Low-Light Pedestrian Detection | arXiv 2025 (2507.02513) | https://arxiv.org/abs/2507.02513v1 | search-verified, preprint | Closest to "thermal fixes pseudo labels": IR detector labels RGB night images. Differ: needs real IR on the images being labeled; our target has no IR. Must be acknowledged. |

## 2. Day→night domain adaptation in driving
| Paper | Venue | Link | Status | Relation |
|---|---|---|---|---|
| Kennerley et al., 2PCNet: Two-Phase Consistency Training for Day-to-Night UDA Object Detection | CVPR 2023 | https://openaccess.thecvf.com/content/CVPR2023/html/Kennerley_2PCNet_Two-Phase_Consistency_Training_for_Day-to-Night_Unsupervised_Domain_Adaptive_Object_CVPR_2023_paper.html | search-verified | Main day→night pseudo-label rival; its NightAug ≈ our night relighting. No privileged modality; online teacher. |
| Sakaridis et al., Guided Curriculum Model Adaptation and Uncertainty-Aware Evaluation for Semantic Nighttime Image Segmentation | ICCV 2019 | https://arxiv.org/abs/1901.05946 | search-verified | Night pseudo labels via a twilight curriculum; we relabel once. |
| Wu et al., DANNet: One-Stage Domain Adaptation Network for Unsupervised Nighttime Semantic Segmentation | CVPR 2021 | https://openaccess.thecvf.com/content/CVPR2021/html/Wu_DANNet_A_One-Stage_Domain_Adaptation_Network_for_Unsupervised_Nighttime_Semantic_CVPR_2021_paper.html | search-verified | Learned relighting; supervises static classes only (people are dynamic). |

## 3. Self-training / copy-paste
| Paper | Venue | Link | Status | Relation |
|---|---|---|---|---|
| Li et al., Cross-Domain Adaptive Teacher for Object Detection | CVPR 2022 | https://arxiv.org/abs/2111.13216 | search-verified | Standard mean-teacher UDA detection baseline; we relabel offline once. |
| He et al., Cross Domain Object Detection by Target-Perceived Dual Branch Distillation | CVPR 2022 | https://openaccess.thecvf.com/content/CVPR2022/html/He_Cross_Domain_Object_Detection_by_Target-Perceived_Dual_Branch_Distillation_CVPR_2022_paper.html | search-verified | Teacher–student UDA detection, no extra modality. |
| Ghiasi et al., Simple Copy-Paste Is a Strong Data Augmentation Method for Instance Segmentation | CVPR 2021 | https://openaccess.thecvf.com/content/CVPR2021/html/Ghiasi_Simple_Copy-Paste_Is_a_Strong_Data_Augmentation_Method_for_Instance_CVPR_2021_paper.html | search-verified | Source of our paste augmentation; our paste masks come from IR, not labels. |

## 4. Datasets and tools
| Item | Link | Status | Use |
|---|---|---|---|
| Ha et al., MFNet, IROS 2017 | https://www.mi.t.u-tokyo.ac.jp/projects/mil_multispectral/index.html | search-verified (IEEE page not opened) | Our data: RGB+IR day/night, person label 2; official polygons for instances. Original tests with RGB+IR; we test RGB only. |
| Hwang et al., KAIST Multispectral Pedestrian, CVPR 2015 | https://openaccess.thecvf.com/content_cvpr_2015/html/Hwang_Multispectral_Pedestrian_Detection_2015_CVPR_paper.html | search-verified | Context only (boxes, no masks). |
| torchvision Mask R-CNN R50-FPN, COCO weights (maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth) | pytorch.org/vision | used in code | Base model for every run. |
| pycocotools COCOeval | github.com/cocodataset/cocoapi | used in code | All AP numbers. |

## Honest positioning (from the search)
Closest three: DADA (privileged modality only in source, UDA), Xu 2017 (thermal at training only, RGB pedestrian), 2PCNet (day→night pseudo labels + night augmentation).
What we add: use the RGB-predicted thermal silhouette on the IR-free target to filter / rescue pseudo labels, for instance segmentation. Not a large novelty on its own (Bouzoulas 2025 labels RGB with real IR); frame it as "DADA-style privileged UDA with thermal, applied to pseudo labels". Only one search targeted near-duplicates, so closer work may exist.
