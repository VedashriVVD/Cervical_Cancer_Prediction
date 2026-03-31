import cv2
from inference.predict import predict

result = predict(
    image_path="dataset/cervix_cancer.jpg",
    model_path="outputs/mask_rcnn.pth"
)

# ✅ SAVE OUTPUT IMAGE
cv2.imwrite("outputs/result.jpg", result)

# ✅ SHOW OUTPUT
cv2.imshow("Cervical Cancer Segmentation", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
