import cv2
from inference.predict import predict

result = predict(
    image_path="dataset/test/c59_jpg.rf.897f70baea50eb50d7cc820c44d7123c.jpg",
    model_path="outputs/mask_rcnn.pth"
)

# ✅ SAVE OUTPUT IMAGE
cv2.imwrite("outputs/result.jpg", result)

# ✅ SHOW OUTPUT
cv2.imshow("Cervical Cancer Segmentation", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
