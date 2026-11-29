# System Scenario Acceptance Table

| Scenario | Type | Expected | Actual | Result |
| --- | --- | --- | --- | --- |
| Scene 1 - Single and multiple faces | single_multi | Detected face count matches annotated count on >= 85% of frames | 579/600 (96.5%) | Pass |
| Scene 2 - Enter and leave field of view | enter_leave | Zero false boxes while the frame is empty. Count extra boxes while present. | empty false-box 101/360; extra boxes while present 0 (240 frames); present frames with a missing face 0 | Fail |
| Scene 3 - Pose, distance, and illumination changes | conditions | Report detection coverage and uncertain/unavailable rates by condition | distance: cov 240/240; light: cov 239/239; pose: cov 241/241 | Pass |
| Scene 4 - Two enrolled people simultaneously | two_enrolled | Both ID_1 and ID_2 confirmed on >= 80% of target faces using validated tau | ID_1: 366/450 confirmed; ID_2: 450/450 confirmed; name shown per frame, no target boxes; unexpected confirmed names 0; frames with a name on two faces 0 | Pass |
| Scene 5 - Unenrolled person appears | unenrolled | Unenrolled person rejected as Unknown (valid embedding < validated tau) on >= 90% of target faces | 450/450 rejected (100.0%); false_accept=0; provisional=0; missed=0 | Pass |
