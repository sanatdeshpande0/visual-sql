"""Per-extractor vocabularies for the federated pipeline.

Three YOLO-World prompt sets with deliberately different granularity, plus
OCR which needs no vocabulary. Kitchen = full EPIC noun inventory (the
ground-truth-aligned set), Food = ingredients/containers, COCO = generic
objects. The hypothesis under test: no single vocabulary covers a kitchen
scene, but their union does.
"""
import os

import pandas as pd

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")


def epic_nouns(path=None):
    """All ~300 EPIC noun classes (the existing kitchen extractor's vocab)."""
    path = path or os.path.join(_ROOT, "data", "epic-annotations",
                                "EPIC_100_noun_classes.csv")
    df = pd.read_csv(path)
    return sorted(df["key"].astype(str).tolist())


COCO_VOCAB = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

# Ingredients, foodstuffs and packaging — what the kitchen vocab underweights
# because EPIC narrators name actions more often than contents.
FOOD_VOCAB = [
    "olive oil", "cooking oil", "milk", "egg", "eggs", "flour", "pasta",
    "spaghetti", "rice", "chicken", "meat", "beef", "pork", "bacon",
    "sausage", "fish", "salmon", "tuna", "prawns", "tomato", "tomatoes",
    "cherry tomatoes", "onion", "red onion", "garlic", "ginger", "salt",
    "pepper", "black pepper", "chili", "paprika", "cumin", "oregano",
    "basil", "herbs", "rosemary", "thyme", "sugar", "brown sugar",
    "butter", "margarine", "cheese", "parmesan", "cheddar", "mozzarella",
    "bread", "baguette", "toast", "lemon", "lime", "vinegar", "balsamic",
    "water", "juice", "orange juice", "apple juice", "wine", "beer",
    "tea", "coffee", "honey", "jam", "peanut butter", "yogurt", "cream",
    "double cream", "milk carton", "sauce", "soy sauce", "ketchup",
    "mustard", "mayonnaise", "soup", "stock", "broth", "noodles",
    "potatoes", "carrot", "cucumber", "lettuce", "spinach", "broccoli",
    "mushrooms", "peppers", "avocado", "banana", "apple", "orange",
    "grapes", "strawberries", "chocolate", "cocoa", "vanilla",
    "baking powder", "yeast", "oats", "cereal", "nuts", "almonds",
    "container", "jar", "glass jar", "tin", "can", "canned food",
    "bottle", "carton", "box", "packet", "bag", "plastic bag", "tupperware",
    "tub", "tray", "cling film", "aluminium foil", "parchment paper",
    "ice", "frozen vegetables", "dough", "pastry", "pizza dough",
]

YOLO_EXTRACTORS = {
    "yw_kitchen": epic_nouns,   # built lazily; existing DBs already carry this
    "yw_food": lambda: FOOD_VOCAB,
    "yw_coco": lambda: COCO_VOCAB,
}

ALL_EXTRACTORS = ["yw_kitchen", "yw_food", "yw_coco", "ocr"]

# Query-time lexical fallback: when a question names something no extractor
# vocabulary contains (e.g. "mug"), the adhoc pass prompts YOLO-World with
# the asked word plus these stand-ins.
SYNONYMS = {
    "mug": ["cup"],
    "glass": ["cup", "wine glass"],
    "stove": ["oven"],
    "fridge": ["refrigerator"],
    "faucet": ["tap", "sink"],
    "cutting-board": ["cutting board"],
    "cuttingboard": ["cutting board"],
    "plastic-wrap": ["cling film"],
    "aluminum-foil": ["aluminium foil"],
    "can-opener": ["opener"],
}
