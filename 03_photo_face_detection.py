from utils.mediapipe_visualization import visualize
from argparse import ArgumentParser

import cv2
import numpy as np
import mediapipe as mp


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("-i", "--image", help="input image path")
    parser.add_argument("-m", "--model", help="mediapipe face detection model")
    return parser.parse_args()

def main():
    args = parse_args()
    image_path = args.image
    model_path = args.model

    cv_image = cv2.imread(image_path)
    if cv_image is None:
        print("Failed to loading image:", image_path)
    else:
        BaseOptions = mp.tasks.BaseOptions
        FaceDetector = mp.tasks.vision.FaceDetector
        FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.IMAGE)
        with FaceDetector.create_from_options(options) as detector:
            cv_image_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv_image_rgb)
            face_detection_result = detector.detect(mp_image)
            image_copy = np.copy(mp_image.numpy_view())
            annotated_image = visualize(image_copy, face_detection_result)
            rgb_annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            cv2.imshow("test", rgb_annotated_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
     

if __name__ == "__main__":
    main()