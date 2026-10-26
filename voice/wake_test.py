
import numpy as np
import sounddevice as sd
from openwakeword.model import Model

MODEL_PATH = r"D:\Human_Centered_Robot\MilkDragon.onnx"
MIC_DEVICE = 1
THRESHOLD = 0.2

wake_model = Model(
    wakeword_models=[MODEL_PATH],
    inference_framework="onnx"
)

print("Listening for Hi Milk Dragon...")
print("Press Ctrl+C to stop.")

try:
    with sd.InputStream(
        samplerate=16000,
        channels=1,
        dtype="int16",
        device=MIC_DEVICE,
        blocksize=1280
    ) as stream:

        while True:
            audio, overflowed = stream.read(1280)

            if overflowed:
                print("Audio overflow detected")

            audio = np.ascontiguousarray(
                audio.reshape(-1)
            )

            scores = wake_model.predict(audio)
            score = max(scores.values())

            if score >= THRESHOLD:
                print(
                    f"Wake word detected! "
                    f"Score: {score:.3f}"
                )
                wake_model.reset()

except KeyboardInterrupt:
    print("\nStopped listening.")
