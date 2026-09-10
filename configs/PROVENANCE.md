# Configuration provenance

The 16 YAML files in this directory are the complete recursive `_BASE_`
dependency closure of the three local Manchu experiment recipes. They were
recovered from the working PaddleDetection experiment directory on 2026-09-06.
The inherited upstream files retain their original PaddleDetection content.
No unrelated model configurations are included.

The recipe correction is `manchu_ppyoloe.yml: snapshot_epoch: 5 -> 1`; its
header comments were subsequently aligned with the v837 dataset split and
300-epoch protocol. The comment-only change does not alter parsed parameters.
The reported best checkpoint is epoch 244; evaluating once per five epochs
cannot select that epoch. Per-epoch validation and saving makes this selection
possible. This corrects the released training recipe; it does not claim that a
fresh stochastic run will select the same epoch or produce identical weights.

Source-file SHA-256 hashes for the current checked-in files:

| File | SHA-256 |
| --- | --- |
| datasets/coco_detection.yml | f5a58eb2e27afe5e635ae613a7d78170c2a3c51d26571c2fad4f7e7afb0f15bc |
| faster_rcnn/_base_/faster_fpn_reader.yml | ed954820c50bc55c9a0ced1b3d7067eae9b05d190f9f08d2585ab8714995d19b |
| faster_rcnn/_base_/faster_rcnn_r50_fpn.yml | ee7dc8201cc8478f8259f4255cc7c0d1c9f9689e0c6448fe295a645fba352057 |
| faster_rcnn/_base_/optimizer_1x.yml | c8c5951cbb24cedf13161cb25046679c3510e6b0465eb586a0dc2d57a94db61c |
| faster_rcnn/faster_rcnn_r50_fpn_1x_coco.yml | e1f5e2fa810f7285b47e440215eb6833655b8db16a8c66b492fa416de45539da |
| faster_rcnn/faster_rcnn_r50_vd_fpn_1x_coco.yml | 56539c136047e5860c842275406f2f35b7731c9ce2cb6b6c0ff1dc4f9d567804 |
| manchu_faster_rcnn.yml | 82db4662285f093f1f5296c785dc0417f04224316cdc09daf32156f1ef6484d7 |
| manchu_ppyoloe.yml | eb25f1b4b29a5142a715bde82c0a973cb944142d1320dc01c47124e21ba9afbf |
| manchu_rtdetr.yml | 97b9c49d3d9da5603be7eb6c9b43b90c88ae9595a82b5c791278d7ad8072b4b6 |
| ppyoloe/_base_/optimizer_80e.yml | 01b3ad614b074bd149ff4a4f93ebe54880978166eeba8121286eaa73bc8cbf42 |
| ppyoloe/_base_/ppyoloe_plus_crn.yml | 058a8f334d9528d4722f2e4c20bce3d047d4c1b264f9dec32e8eb7916b5a5838 |
| ppyoloe/_base_/ppyoloe_plus_reader.yml | b3dc68dffc338cf3bdfc8b18cb0c98cdc71791537e41d5c514c5570a2a8d5e1e |
| rtdetr/_base_/optimizer_6x.yml | b113afa2003bedba43486fcb90f6b771ef161b1a169227356f3e0afd998bbdd4 |
| rtdetr/_base_/rtdetr_r50vd.yml | f86c8792571b3ca3974cda4ced4756766b95a504bec73083fccb2d6221ca9d21 |
| rtdetr/_base_/rtdetr_reader.yml | af9e119f1637f72022385a43480e6c10c0198f493695d8503d02bfa68659e0b4 |
| runtime.yml | 84ab093e2e070ab635126e0da0c06b50dce65b46595c80ba7988b0affe58e6d5 |

The detection worker also records the SHA-256 of every effective configuration
file in each prediction run's metadata.
