from backend.app.services.prediction_service import predict_image

with open("sample.jpg", "rb") as image_file:
    image_bytes = image_file.read()

result = predict_image(image_bytes)

print("Prediction Result:", result)