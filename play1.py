from PIL import Image
import numpy as np

img=Image.open('tree.png')
array_img=np.array(img)
print(array_img)
img.show()