from utils.mediapipe_visualization import visualize
from argparse import ArgumentParser
import cv2
import numpy as np
import mediapipe as mp

def parse_args():
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", help="mediapipe face detection model path")
    return parser.parse_args()

def main():
    args = parse_args()
    mp_model = args.model
    cap = cv2.VideoCapture(0)

    BaseOptions = mp.tasks.BaseOptions
    FaceDetector = mp.tasks.vision.FaceDetector
    FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=mp_model),
        running_mode=VisionRunningMode.IMAGE)
    with FaceDetector.create_from_options(options) as detector:
        while True:
            _, frame = cap.read()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            face_detection_result = detector.detect(mp_image)
            image_copy = np.copy(mp_image.numpy_view())
            annotated_image = visualize(image_copy, face_detection_result)
            rgb_annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            cv2.imshow("ann frame", rgb_annotated_image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()