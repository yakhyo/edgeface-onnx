# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse

import cv2

from model import EdgeFace
from uniface import compute_similarity
from uniface.detection import create_detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EdgeFace Face Recognition - Compare two face images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image1", type=str, help="Path to first image")
    parser.add_argument("image2", type=str, help="Path to second image")
    parser.add_argument("--detector", type=str, default="scrfd", choices=["scrfd", "retinaface"])
    parser.add_argument("--recognition-path", type=str, default="weights/edgeface_xxs.onnx")
    parser.add_argument("--threshold", type=float, default=0.4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("Initializing models...")
    detector = create_detector(args.detector)
    recognizer = EdgeFace(model_path=args.recognition_path)

    print(f"Comparing: {args.image1} vs {args.image2}")

    image1 = cv2.imread(args.image1)
    image2 = cv2.imread(args.image2)

    if image1 is None or image2 is None:
        print("Error: Could not read one or both images.")
        return

    faces1 = detector.detect(image1)
    faces2 = detector.detect(image2)

    if len(faces1) == 0 or len(faces2) == 0:
        print("Error: Could not detect face in one or both images.")
        return

    emb1 = recognizer.get_normalized_embedding(image1, faces1[0].landmarks)
    emb2 = recognizer.get_normalized_embedding(image2, faces2[0].landmarks)

    similarity = compute_similarity(emb1, emb2, normalized=True)

    match_status = "MATCH" if similarity >= args.threshold else "NO MATCH"
    print(f"\nSimilarity: {similarity:.4f}")
    print(f"Threshold: {args.threshold}")
    print(f"Result: {match_status}")


if __name__ == "__main__":
    main()
