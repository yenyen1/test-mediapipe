import cv2
from argparse import ArgumentParser


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("-i", "--image", type=str, help="input jpg image")
    return parser.parse_args()


def main():
    args = parse_args()
    image = cv2.imread(args.image)

    if image is None:
        print("image failed")
    else:
        # print("type:", type(image))
        print("shape:", image.shape)
        cv2.circle(image, (208, 71), 23, (0, 0, 225), 3)
        image_left = image[:, :140, :]
        image_right = image[:, 140:, :]
        cv2.imshow("left", image_left)
        cv2.imshow("right", image_right)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
