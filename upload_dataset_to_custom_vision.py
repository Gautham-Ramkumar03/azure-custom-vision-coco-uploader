"""Upload a COCO-format object-detection dataset to Azure Custom Vision.

Creates a Custom Vision object-detection project, converts COCO bounding boxes
into Custom Vision's normalized regions, and uploads images with their regions
in batches.

Credentials are read from a config file (default: config.ini) so no keys live
in the code. Only ENDPOINT and training_key are required to upload.

Usage:
    python upload_dataset_to_custom_vision.py --data ./my-dataset --name my-project
"""

import os
import json
import argparse
import time
import uuid
import configparser

from tqdm import tqdm
from azure.cognitiveservices.vision.customvision.training import CustomVisionTrainingClient
from azure.cognitiveservices.vision.customvision.training.models import (
    ImageFileCreateBatch,
    ImageFileCreateEntry,
    Region,
)
from msrest.authentication import ApiKeyCredentials


def load_config(config_file):
    """Load API keys and endpoint from the config file."""
    config = configparser.ConfigParser()
    if not config.read(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")

    section = config["CustomVision"]
    return {
        "ENDPOINT": section["ENDPOINT"],
        "training_key": section["training_key"],
        # Optional — only needed if you later run predictions.
        "prediction_key": section.get("prediction_key", ""),
        "prediction_resource_id": section.get("prediction_resource_id", ""),
    }


def load_coco_annotations(annotation_file):
    """Load COCO format annotations."""
    with open(annotation_file, "r") as f:
        return json.load(f)


def convert_coco_to_custom_vision(annotations):
    """Convert COCO annotations to Custom Vision normalized regions."""
    # Map image_id -> file_name and image_id -> (width, height).
    image_id_to_file_name = {img["id"]: img["file_name"] for img in annotations["images"]}
    image_id_to_size = {img["id"]: (img["width"], img["height"]) for img in annotations["images"]}

    # Map category_id -> category_name.
    category_id_to_name = {cat["id"]: cat["name"] for cat in annotations["categories"]}

    # Group annotations by image_id.
    image_annotations = {}
    for ann in annotations["annotations"]:
        image_id = ann["image_id"]
        img_width, img_height = image_id_to_size[image_id]

        # COCO bbox format is [x, y, width, height]; normalize to 0..1.
        x, y, width, height = ann["bbox"]
        image_annotations.setdefault(image_id, []).append({
            "category_name": category_id_to_name[ann["category_id"]],
            "left": x / img_width,
            "top": y / img_height,
            "width": width / img_width,
            "height": height / img_height,
        })

    # Map file_name -> regions.
    file_annotations = {}
    for image_id, regions in image_annotations.items():
        if image_id in image_id_to_file_name:
            file_annotations[image_id_to_file_name[image_id]] = regions

    return file_annotations


def create_custom_vision_project(trainer, project_name=None):
    """Create a new Custom Vision project for object detection (General domain)."""
    obj_detection_domain = next(
        domain for domain in trainer.get_domains()
        if domain.type == "ObjectDetection" and domain.name == "General"
    )

    if not project_name:
        project_name = str(uuid.uuid4())

    print(f"Creating project: {project_name}")
    return trainer.create_project(project_name, domain_id=obj_detection_domain.id)


def upload_images_with_regions(trainer, project_id, dataset_dir, file_annotations, tag_mapping, batch_size=64):
    """Upload images to Custom Vision with their region annotations, in batches."""
    all_images = list(file_annotations.keys())
    total_batches = (len(all_images) + batch_size - 1) // batch_size
    successfully_uploaded = []

    with tqdm(total=len(all_images), desc="Uploading images") as pbar:
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(all_images))
            batch_images = all_images[start_idx:end_idx]

            tagged_images_with_regions = []
            for file_name in batch_images:
                regions = [
                    Region(
                        tag_id=tag_mapping[region["category_name"]].id,
                        left=region["left"],
                        top=region["top"],
                        width=region["width"],
                        height=region["height"],
                    )
                    for region in file_annotations[file_name]
                ]

                image_path = os.path.join(dataset_dir, file_name)
                try:
                    with open(image_path, "rb") as image_contents:
                        tagged_images_with_regions.append(
                            ImageFileCreateEntry(
                                name=file_name,
                                contents=image_contents.read(),
                                regions=regions,
                            )
                        )
                except Exception as e:
                    print(f"Error reading image {file_name}: {e}")
                    continue

            if tagged_images_with_regions:
                try:
                    upload_result = trainer.create_images_from_files(
                        project_id, ImageFileCreateBatch(images=tagged_images_with_regions)
                    )
                    if upload_result.is_batch_successful:
                        successfully_uploaded.extend(batch_images)
                    else:
                        for i, image in enumerate(upload_result.images):
                            if image.status == "OK":
                                successfully_uploaded.append(batch_images[i])
                            else:
                                print(f"Failed to upload {batch_images[i]}: {image.status}")
                except Exception as e:
                    print(f"Error uploading batch {batch_idx + 1}/{total_batches}: {e}")
                    time.sleep(2)  # brief back-off before continuing

            pbar.update(len(batch_images))

    return successfully_uploaded


def find_annotation_files(dataset_dir):
    """Find COCO annotation files in the dataset root and train/valid/test splits."""
    annotation_files = []

    root_annotation = os.path.join(dataset_dir, "_annotations.coco.json")
    if os.path.exists(root_annotation):
        annotation_files.append((dataset_dir, root_annotation))

    for split in ["train", "valid", "test"]:
        split_dir = os.path.join(dataset_dir, split)
        split_annotation = os.path.join(split_dir, "_annotations.coco.json")
        if os.path.isdir(split_dir) and os.path.exists(split_annotation):
            annotation_files.append((split_dir, split_annotation))

    return annotation_files


def main():
    parser = argparse.ArgumentParser(description="Upload a COCO-format dataset to Azure Custom Vision")
    parser.add_argument("--data", required=True, help="Path to the dataset folder")
    parser.add_argument("--name", default=None, help="Custom Vision project name (UUID if not specified)")
    parser.add_argument("--config", default="config.ini", help="Path to configuration file")
    parser.add_argument("--batch_size", type=int, default=64, help="Images per upload batch")
    args = parser.parse_args()

    # Load configuration.
    try:
        config = load_config(args.config)
    except Exception as e:
        print(f"Error loading configuration: {e}")
        print("Copy config.example.ini to config.ini and fill in ENDPOINT and training_key.")
        return

    # Authenticate the training client.
    try:
        credentials = ApiKeyCredentials(in_headers={"Training-key": config["training_key"]})
        trainer = CustomVisionTrainingClient(config["ENDPOINT"], credentials)
    except Exception as e:
        print(f"Error authenticating with Custom Vision: {e}")
        return

    # Create the project.
    try:
        project = create_custom_vision_project(trainer, args.name)
        print(f"Created project: {project.name} (ID: {project.id})")
    except Exception as e:
        print(f"Error creating Custom Vision project: {e}")
        return

    # Find annotation files.
    annotation_files = find_annotation_files(args.data)
    if not annotation_files:
        print(f"No COCO annotation files (_annotations.coco.json) found in {args.data}")
        return
    print(f"Found {len(annotation_files)} annotation file(s)")

    total_uploaded = 0
    total_images = 0
    all_categories = set()
    tag_mapping = {}

    for dataset_dir, annotation_file in annotation_files:
        print(f"Processing annotations from {annotation_file}")
        try:
            annotations = load_coco_annotations(annotation_file)
            print(f"  - Loaded {len(annotations['images'])} images and {len(annotations['annotations'])} annotations")

            category_names = [cat["name"] for cat in annotations["categories"]]
            all_categories.update(category_names)

            # Create any tags not yet created in the project.
            missing_categories = [c for c in category_names if c not in tag_mapping]
            for category in missing_categories:
                tag_mapping[category] = trainer.create_tag(project.id, category)
            if missing_categories:
                print(f"  - Created {len(missing_categories)} new tag(s)")

            file_annotations = convert_coco_to_custom_vision(annotations)
            print(f"  - Converted annotations for {len(file_annotations)} images")
            total_images += len(file_annotations)

            uploaded = upload_images_with_regions(
                trainer, project.id, dataset_dir, file_annotations, tag_mapping, batch_size=args.batch_size
            )
            print(f"  - Successfully uploaded {len(uploaded)} images")
            total_uploaded += len(uploaded)

        except Exception as e:
            print(f"Error processing {annotation_file}: {e}")

    print("\nUpload Summary:")
    print(f"Total images found: {total_images}")
    print(f"Total images uploaded: {total_uploaded}")
    print(f"Total categories/tags: {len(all_categories)}")
    print(f"Project ID: {project.id}")
    print(f"Project Name: {project.name}")
    print("Dataset upload complete!")


if __name__ == "__main__":
    main()
