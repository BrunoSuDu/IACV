# Assignment 3 volunteer consent

## Purpose

Participation is voluntary. The application runs locally on the student's laptop for the facial analysis course evaluation and demonstration. It does not use cloud services. You can decline any part below, stop at any time, or ask the student to delete your material.

## What you are asked to do

| Activity | What it involves |
| --- | --- |
| Identity photos | You take photos of your face with your own phone, or the student takes them with your permission: front, head turned, smiling, and some test photos (far away, dim light, partly covered). You then send them to the student. If you are not enrolled, you only provide a few photos for the "unknown person" tests. |
| Scene recordings | Short videos (15–24 s each) recorded with the laptop camera in which you sit, walk in or out, turn your head or move naturally. Another volunteer may be in the same video. |
| Demonstration video (optional) | A screen recording of the application replaying a scene video, showing your face with the boxes and labels the application draws. |

## What is saved

| Item | Where (on the student's laptop only) |
| --- | --- |
| Your photos | `data/identity/photos/<your name or alias>/` |
| Name or alias and one face template (an average of 5 face embeddings, not an image) | `gallery/templates.sqlite3` |
| List linking your name or alias to a code such as `ID_1` or `UNK_1` | `data/identity/photos_eval/pseudonyms.json` |
| Scene videos and the application's logs for them (frame times, face boxes and scores, displayed name or alias, apparent age, dataset-defined gender label, facial expression) | `data/identity/eval/` |
| Demonstration video, only if you agree below | The student's laptop, until the course assessment is complete |

These files are not uploaded or committed to the course repository. The results and the report use only codes (`ID_1`, `UNK_1`), counts and rates. They contain no names and no face images. Only the demonstration video, if you agree to it, shows your face.

The age, gender label and expression shown by the application are model predictions about appearance. They do not describe your identity, your gender identity or your feelings.

## Retention and deletion

The student deletes your photos, videos, template, logs and the name-to-code list when the course assessment is complete, or earlier if you ask. To delete your template, the student selects your name in the application and chooses **Delete**, or uses **Clear gallery**. The student also deletes your folders under `data/identity/` and any demonstration video showing you, then confirms this to you. If you withdraw after the results are computed, the student removes your data and recomputes the results without it.

## Consent

- [ ] I agree to provide identity photos and to their local use for the identity evaluation.
- [ ] I agree to be enrolled under the chosen name or alias, with my face template stored locally.
- [ ] I agree to appear in the scene recordings, possibly together with another volunteer, and to their local use for the system evaluation.
- [ ] I agree to a demonstration video showing my face being shown in the course demonstration (optional).

Participant name or alias ____________________

Student contact ____________________

Scenes or material agreed to ____________________

Signature ____________________    Date ____________________
