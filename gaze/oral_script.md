# Oral Script — Seeing Intent

Michael Wu · 5 slides · spoken English only

Total ≈ 4:20 at a steady 140 words a minute (607 words), plus about 1:00 for the optional live demo on slide 3.

---

## Slide 1 · 01 — Purpose — Seeing intent.

*≈0:40 · 96 words*

Good morning, I’m Michael Wu. Our robot is built to help older adults, and many of them can’t always say what they need. After a stroke, words may come slowly or not at all. Some people lose the word they are looking for, and some can’t speak at all. But people still look at what they want.

The purpose of my component is to give the robot that second, silent channel: to work out what the person is looking at. I didn’t train new models. I chose proven open-source ones and integrated them into one system.

## Slide 2 · 02 — Application Scenarios — Where a silent channel helps.

*≈0:40 · 93 words*

Where does this help? First, ambiguous requests. Someone says, “Can you bring me that?”, and gaze tells the robot which table “that” is. Second, users who cannot speak. Looking steadily at a table is itself the request. Third, facing the person. The system knows where the person is standing, so the robot can turn to face them before it interacts.

These three work today, in our test field with three tables around the person. The fourth is the next step: combining gaze with our speech module, so that “that one” is resolved automatically.

## Slide 3 · 03 — How It Works — From a face to “which table”, 31 times a second.

*≈1:05 · 156 words*

How does it work? In four steps.

Capture: the OAK-D camera gives a colour image, stereo depth, an IMU, and a 12-megapixel sensor.

Face: MediaPipe finds 478 face landmarks. Fitting them to a 3D face model gives the head pose, and stereo depth gives the real distance.

Eyes: the landmarks steer a crop window on the camera, which cuts both eyes out of the full-resolution image. I locate the iris to subpixel precision and turn it into a gaze direction with an eye model.

Decision: a geometric model of the room finds which table the gaze ray points at, with stability logic so that a passing glance doesn’t change the answer.

On ten recorded sessions, it was 95 percent correct per frame with no training, and 100 percent, with no answer flips, once the stability logic is applied. It runs at about 31 frames per second. These numbers come from me only, so they are optimistic.

[Optional live demo: switch to localhost:8080, calibrate by looking at the lens, then look left, middle and right.]

## Slide 4 · 04 — Existing Tools — What I reused, and how I call it.

*≈1:15 · 175 words*

These are the existing tools, and how I call them.

The OAK-D is programmed through Luxonis’ DepthAI library. I build a pipeline that runs on the camera itself: stereo depth aligned to the colour image, an image-manipulation node that cuts out the eyes, and the IMU. The results come back to Python through queues.

MediaPipe’s Face Landmarker runs in video mode. I call detect_for_video on every frame and get 478 landmarks. The model file is pinned to one version and checked against a checksum.

MediaPipe’s canonical face model gives the 3D reference points, and OpenCV’s solvePnP fits about 60 rigid landmarks to it, using the camera’s factory calibration.

Everything ends in one interface for the rest of the robot: a JSON endpoint at /pose, about 30 times a second, and /robot, where the robot sends its heading back.

To be clear: we trained no neural network. Our own code is the geometry, the eye model and iris refinement, the fusion, the room model and the stability logic. All the tools are Apache-2.0 or MIT licensed.

## Slide 5 · 05 — Next Steps — From the lab to older adults.

*≈0:35 · 87 words*

What’s next? Most important is testing with older adults, including seated users. Glasses, heavier eyelids and limited neck movement may all lower accuracy, and wheelchair users need the camera re-aimed.

Second, linking with our speech module, so that “that one” resolves to a table automatically.

Third, measuring gaze accuracy in degrees against ground truth, which I haven’t done yet.

And because the system is built from separate components, if MediaPipe struggles on older faces, only that one stage needs replacing.

Thank you. I’m happy to take questions.
