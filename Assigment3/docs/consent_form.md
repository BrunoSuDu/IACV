# Assignment 3 volunteer consent

## Purpose

Participation is voluntary. The application is used locally for the facial analysis course demonstration and evaluation. You can decline enrollment or recording, stop a session, or ask the student running the application to delete your material.

## What is saved

| Activity | Local files |
| --- | --- |
| Enrollment | The chosen name or alias and one mean face template in `gallery/templates.sqlite3`. The application calculates the template from five frames. |
| Identity calibration | Video of each consenting participant and a session record under `data/identity/`. The record includes the participant's role, the enrolled alias when applicable, the recording time, and video details. |
| Evaluation | If collected with permission, source frames or clips and aligned face crops are kept in `data/identity/` for evaluation. JSONL logs in `results/` may contain frame times, face boxes and scores, displayed names or aliases, and apparent age, dataset-defined gender label, and facial expression predictions. |

These files stay on the student's machine. Course results use aggregate counts and metrics. Permission for a clip or image to appear in a course demonstration is requested separately below.

## Retention and deletion

The student deletes identifiable material when the course demonstration and assessment are complete, or earlier at your request. To remove an enrolled template, select the name and choose **Delete**, or use **Clear gallery** to remove every template. For recordings, crops and logs, delete the corresponding session folders from `data/identity/` and relevant files from `results/`. The student can use the session time and alias to locate the files and confirm deletion.

## Consent

- [ ] I agree to enrollment under the chosen alias and local storage of the template.
- [ ] I agree to the specified local recording and evaluation logs for the course.
- [ ] I agree to the specified image or clip being shown in the course demonstration (optional).

Participant name or alias ____________________

Student contact ____________________

Recording or demonstration material agreed to ____________________

Signature ____________________    Date ____________________
