from fastapi import FastAPI, UploadFile, File
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import uvicorn
import streamlit as st

check_image = FastAPI()

class_names = torch.load('labels.pth')


class Image(nn.Module):
  def __init__(self, *args, **kwargs) -> None:
     super().__init__(*args, **kwargs)
     self.first = nn.Sequential(
         nn.Conv2d(3, 32, kernel_size=3, padding=1),
         nn.ReLU(),
         nn.MaxPool2d(2),
         nn.Conv2d(32, 64, kernel_size=3, padding=1),
         nn.ReLU(),
         nn.MaxPool2d(2)

     )

     self.second = nn.Sequential(
         nn.Flatten(),
         nn.Linear(64 * 7 *7, 128),
         nn.ReLU(),
         nn.Linear(128, 6)
     )

  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x


model = Image()
model.load_state_dict(torch.load('model.pth'))

model.eval()

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

])

st.title('Image+Streamlit')

file = st.file_uploader('Выберите изображение', type=['png', 'jpg', 'jpeg'])
if file is None:
    st.info('Выбер правильный файл')
else:
    st.image(file, caption='Загруженное изображение')

    if st.button('Определить изображение'):
        try:
            image_data = file.read()
            img = Image.open(io.BytesIO(image_data)).convert("RGB")
            img_tensor = test_transform(img).unsqueeze(0)

            with torch.no_grad():
                y_pred = model(img_tensor)
                predicted_index = torch.argmax(y_pred, dim=1).item()
                predicted_class = class_names[predicted_index]

            st.write({"predicted_class": {predicted_class}})

        except Exception as e:
            st.exception(f'Error: str{e}')


