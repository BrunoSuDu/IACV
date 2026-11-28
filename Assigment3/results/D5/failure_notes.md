# D5 检测典型失败样例分析

主分析检测器：**SCRFD-10G**（640×640，score ≥ 0.5，IoU ≥ 0.5）。图中**绿框**为有效标注真值（加粗绿框标注该类别漏检目标），**红框**为检测输出。

> 每条的英文原因句由脚本按类别模板生成，只说明该类别的常见原因，不是逐图结论。逐图观察以 `docs/method_notes.md` 第 1 节“D5 失败样例逐类图像观察”为准，其中有的漏检另有原因，例如 `large_pose_04` 是预测框与 GT 框定义不同导致 IoU < 0.5，`heavy_occlusion_03` 是海报类的非自然标注。

## Small Faces (<24 px height)

- 【主样例】 `small_face_01.jpg` (`5--Car_Accident/5_Car_Accident_Accident_5_202.jpg`): Contains 2 missed small valid face(s) (height 8–10 px, width 8–8 px). After 640×640 letterboxing, tiny faces shrink below the effective receptive scale of stride-8 anchors and fall below score 0.5 (SCRFD-10G missed 2/2, SCRFD-0.5G missed 2/2, YuNet missed 2/2).
- 【扩展 #2】 `small_face_02.jpg` (`21--Festival/21_Festival_Festival_21_225.jpg`): Contains 2 missed small valid face(s) (height 10–11 px, width 7–9 px). After 640×640 letterboxing, tiny faces shrink below the effective receptive scale of stride-8 anchors and fall below score 0.5 (SCRFD-10G missed 2/2, SCRFD-0.5G missed 2/2, YuNet missed 2/2).
- 【扩展 #3】 `small_face_03.jpg` (`45--Balloonist/45_Balloonist_Balloonist_45_692.jpg`): Contains 6 missed small valid face(s) (height 10–15 px, width 7–12 px). After 640×640 letterboxing, tiny faces shrink below the effective receptive scale of stride-8 anchors and fall below score 0.5 (SCRFD-10G missed 6/6, SCRFD-0.5G missed 6/6, YuNet missed 5/6).
- 【扩展 #4】 `small_face_04.jpg` (`2--Demonstration/2_Demonstration_Demonstration_Or_Protest_2_915.jpg`): Contains 5 missed small valid face(s) (height 11–18 px, width 8–17 px). After 640×640 letterboxing, tiny faces shrink below the effective receptive scale of stride-8 anchors and fall below score 0.5 (SCRFD-10G missed 5/5, SCRFD-0.5G missed 5/5, YuNet missed 4/5).

## Large / Atypical Head Pose

- 【主样例】 `large_pose_01.jpg` (`20--Family_Group/20_Family_Group_Family_Group_20_90.jpg`): Contains 1 missed atypical-pose face(s) (height 138–138 px, non-occluded). Extreme yaw/profile angle hides one eye and distorts facial geometry relative to canonical frontal training priors (SCRFD-10G missed 1/1, SCRFD-0.5G missed 1/1, YuNet missed 1/1).
- 【扩展 #2】 `large_pose_02.jpg` (`50--Celebration_Or_Party/50_Celebration_Or_Party_houseparty_50_345.jpg`): Contains 1 missed atypical-pose face(s) (height 112–112 px, non-occluded). Extreme yaw/profile angle hides one eye and distorts facial geometry relative to canonical frontal training priors (SCRFD-10G missed 1/1, SCRFD-0.5G missed 1/1, YuNet missed 1/1).
- 【扩展 #3】 `large_pose_03.jpg` (`21--Festival/21_Festival_Festival_21_414.jpg`): Contains 1 missed atypical-pose face(s) (height 92–92 px, non-occluded). Extreme yaw/profile angle hides one eye and distorts facial geometry relative to canonical frontal training priors (SCRFD-10G missed 1/1, SCRFD-0.5G missed 1/1, YuNet missed 1/1).
- 【扩展 #4】 `large_pose_04.jpg` (`12--Group/12_Group_Team_Organized_Group_12_Group_Team_Organized_Group_12_536.jpg`): Contains 1 missed atypical-pose face(s) (height 84–84 px, non-occluded). Extreme yaw/profile angle hides one eye and distorts facial geometry relative to canonical frontal training priors (SCRFD-10G missed 1/1, SCRFD-0.5G missed 1/1, YuNet missed 1/1).

## Heavy Facial Occlusion

- 【主样例】 `heavy_occlusion_01.jpg` (`2--Demonstration/2_Demonstration_Political_Rally_2_940.jpg`): Contains 1 missed heavily occluded face(s) (height 230–230 px, typical pose). Major facial landmarks are blocked by foreground objects/hands/crowds, reducing confidence below the 0.5 threshold (SCRFD-10G missed 1/1, SCRFD-0.5G missed 1/1, YuNet missed 1/1).
- 【扩展 #2】 `heavy_occlusion_02.jpg` (`2--Demonstration/2_Demonstration_Protesters_2_260.jpg`): Contains 1 missed heavily occluded face(s) (height 92–92 px, typical pose). Major facial landmarks are blocked by foreground objects/hands/crowds, reducing confidence below the 0.5 threshold (SCRFD-10G missed 1/1, SCRFD-0.5G missed 1/1, YuNet missed 0/1).
- 【扩展 #3】 `heavy_occlusion_03.jpg` (`38--Tennis/38_Tennis_Tennis_38_692.jpg`): Contains 1 missed heavily occluded face(s) (height 352–352 px, typical pose). Major facial landmarks are blocked by foreground objects/hands/crowds, reducing confidence below the 0.5 threshold (SCRFD-10G missed 1/1, SCRFD-0.5G missed 1/1, YuNet missed 1/1).
- 【扩展 #4】 `heavy_occlusion_04.jpg` (`20--Family_Group/20_Family_Group_Family_Group_20_193.jpg`): Contains 1 missed heavily occluded face(s) (height 161–161 px, typical pose). Major facial landmarks are blocked by foreground objects/hands/crowds, reducing confidence below the 0.5 threshold (SCRFD-10G missed 1/1, SCRFD-0.5G missed 0/1, YuNet missed 1/1).

