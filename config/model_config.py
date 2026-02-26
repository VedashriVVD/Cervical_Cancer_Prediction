NUM_CLASSES = 4  # background + mild + moderate + severe

BACKBONE = "resnet50"
PRETRAINED = True

FREEZE_BACKBONE = True
FREEZE_LAYERS_UPTO = "layer2"
